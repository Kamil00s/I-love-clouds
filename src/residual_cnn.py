# Mit OpenAI Codex erstellt.
# Residual-CNN ohne vortrainierte Gewichte trainieren.
"""SkyClass residual CNN, trained from scratch. Run via notebook 12."""
from dataclasses import asdict, dataclass
from functools import lru_cache
import random

import numpy as np
from PIL import Image, ImageEnhance
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from src.artifacts import EXCLUDE
from src.neural_inputs import DATA, ROOT, fill_highlights, training
from src.optimization import read


@dataclass(frozen=True)
class Config:
    size: int = 224
    highlights: bool = False
    camera: bool = False
    fold: int = 0
    epochs: int = 100
    patience: int = 15
    batch: int = 32
    lr: float = .001
    seed: int = 42
    tta: bool = True
    smoke: bool = False
    view: str = "rgb"


PRESETS = {'A': {}, 'B': {'highlights': True},
           'C': {'highlights': True, 'camera': True}, 'D': {'size': 384}}


class Block(nn.Module):
    def __init__(self, a, b, stride):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
            nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
        self.skip = nn.Identity() if a == b and stride == 1 else nn.Sequential(
            nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b))

    def forward(self, x):
        return torch.relu(self.branch(x) + self.skip(x))


def network():
    return nn.Sequential(
        nn.Conv2d(3, 32, 5, 2, 2, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
        nn.MaxPool2d(3, 2, 1), Block(32, 32, 1), Block(32, 64, 2),
        Block(64, 128, 2), Block(128, 256, 2), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Dropout(.4), nn.Linear(256, 7))


@lru_cache
def camera_pixels(n):
    mask = np.array(Image.fromarray(EXCLUDE).resize((n,n), Image.Resampling.NEAREST))
    y,x = np.ogrid[:n,:n]
    sky = np.hypot(y-(n-1)/2, x-(n-1)/2) < n*.5
    nearest = distance_transform_edt(mask | ~sky, return_distances=False, return_indices=True)
    return mask & sky, nearest


def preprocess(path, cfg):
    if cfg.view != 'rgb':
        from src.sami.views import load_rgba, make_views
        # The original alpha channel defines the sky for equalization.
        raw = ROOT/'skyclass-dataset'/'images'/path.name
        rgb, sky = load_rgba(raw)
        if cfg.highlights:
            rgb = fill_highlights(rgb)
        view = make_views(rgb, sky)[cfg.view]
        rgb = np.array(Image.fromarray(view).resize((cfg.size,)*2, Image.Resampling.LANCZOS))
        return replace_camera(rgb, cfg)
    with Image.open(path) as im:
        image = im.convert('RGB')
        if 'A' in im.getbands():
            image = Image.new('RGB',im.size)
            image.paste(im,mask=im.getchannel('A'))
        rgb = np.array(image.resize((cfg.size,)*2, Image.Resampling.LANCZOS))
    if cfg.highlights:
        rgb = fill_highlights(rgb)
    return replace_camera(rgb, cfg)


def replace_camera(rgb, cfg):
    if cfg.camera:
        mask, nearest = camera_pixels(cfg.size)
        rgb[mask] = rgb[nearest[0][mask], nearest[1][mask]]
    return rgb


class Images(Dataset):
    def __init__(self, pixels, labels, indices, augment=False):
        self.pixels, self.labels, self.indices = pixels, labels, indices
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        rgb = self.pixels[i]
        if self.augment:
            im = Image.fromarray(rgb).rotate(random.uniform(0,360), Image.Resampling.BILINEAR)
            if random.random() < .5:
                im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < .5:
                im = im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            im = ImageEnhance.Brightness(im).enhance(random.uniform(.92,1.08))
            im = ImageEnhance.Contrast(im).enhance(random.uniform(.92,1.08))
            rgb = np.array(im)
        x = torch.from_numpy(rgb).permute(2,0,1).float()/127.5-1
        if self.augment:
            x = (x + .01*torch.randn_like(x)).clamp(-1,1)
        return x, int(self.labels[i])


@lru_cache
def rebuild_folds():
    from sklearn.model_selection import StratifiedGroupKFold
    from src.advanced_features import dup_groups
    source = ROOT/'skyclass-dataset'
    rows = read(source/'manifest.csv')
    groups = dup_groups([source/r['path'] for r in rows])
    groups = groups[np.array([r['split']=='train' for r in rows])]
    rows = [r for r in rows if r['split']=='train']
    y = np.array([int(r['label']) for r in rows])
    folds = np.full(len(rows),-1)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    for k,(_,ix) in enumerate(cv.split(np.zeros(len(y)),y,groups)):
        folds[ix] = k
    return rows,y,groups,folds


def splits(cfg):
    saved = ROOT/'experiments/results/advanced/predictions.csv'
    if saved.exists() and (DATA/'manifest.csv').exists():
        rows, y, folds = training()
        groups = np.array([r['group'] for r in read(saved)])
    else:
        rows, y, groups, folds = rebuild_folds()
    outer = np.flatnonzero(folds == cfg.fold)
    pool = np.flatnonzero(folds != cfg.fold)
    splitter = GroupShuffleSplit(n_splits=100, test_size=.15, random_state=cfg.seed)
    for a,b in splitter.split(pool, groups=groups[pool]):
        fit, stop = pool[a], pool[b]
        if len(set(y[fit])) == len(set(y[stop])) == 7:
            break
    else:
        raise ValueError('Could not create an inner split containing all classes')
    if cfg.smoke:
        def small(ix, count):
            return np.concatenate([ix[y[ix]==k][:count] for k in range(7)])
        fit, stop, outer = small(fit,4), small(stop,2), small(outer,2)
    assert len(outer) and set(groups[fit]).isdisjoint(groups[stop])
    assert set(groups[pool]).isdisjoint(groups[outer])
    return rows, y, fit, stop, outer


@torch.inference_mode()
def predict(model, loader, device, tta=False):
    model.eval()
    probs = []
    for x,_ in loader:
        x = x.to(device)
        if tta:
            p = sum(model(torch.rot90(view,k,(2,3))).softmax(1)
                    for view in (x,x.flip(3)) for k in range(4))/8
        else:
            p = model(x).softmax(1)
        probs.append(p.cpu())
    return torch.cat(probs).numpy()


def score(y, p):
    return float(f1_score(y, p.argmax(1), labels=range(7), average='macro', zero_division=0))


def run(cfg, directory, device='cpu', resume=True, workers=0):
    """Save best weights and an epoch-boundary restart checkpoint per run."""
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rows, y, fit, stop, outer = splits(cfg)
    source = DATA.parent/'rgb_769_trim0'
    if not source.is_dir():
        source = ROOT/'skyclass-dataset'
    ids = [r['image_id'] for r in rows]
    signature = dict(config=asdict(cfg), ids=ids, labels=y.tolist(), source=source.name,
                     fit=fit.tolist(), stop=stop.tolist(), outer=outer.tolist())
    directory.mkdir(parents=True, exist_ok=True)
    last, best = directory/'last.pt', directory/'best.pt'
    if last.exists() and not resume:
        raise FileExistsError('Choose a fresh run directory or enable resume')
    model = network().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=.05)
    history, best_score, best_epoch = [], -1., 0
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        state['signature']['config'].setdefault('view', 'rgb')
        if state['signature'] != signature:
            raise ValueError('Settings or data changed. Choose a new run directory.')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        history, best_score, best_epoch = state['history'], state['best_score'], state['best_epoch']
    print(f'Fit {len(fit)} | early stop {len(stop)} | held out {len(outer)} | {device}')
    pixels = {i:preprocess(source/rows[i]['path'],cfg) for i in np.r_[fit,stop,outer]}

    def loader(ix, augment=False):
        return DataLoader(Images(pixels,y,ix,augment), batch_size=cfg.batch,
                          shuffle=augment, num_workers=workers, pin_memory=device=='cuda')

    def save(obj,path):
        tmp = path.with_suffix('.tmp')
        torch.save(obj,tmp)
        tmp.replace(path)

    train, valid = loader(fit,True), loader(stop)
    for epoch in range(len(history)+1,cfg.epochs+1):
        if len(history)-best_epoch >= cfg.patience:
            break
        random.seed(cfg.seed+epoch)
        torch.manual_seed(cfg.seed+epoch)
        model.train()
        total = 0.
        for x,t in train:
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x.to(device)),t.to(device))
            loss.backward()
            opt.step()
            total += loss.item()*len(t)
        schedule.step()
        metric = score(y[stop],predict(model,valid,device))
        history.append(dict(epoch=epoch,loss=total/len(fit),macro_f1=metric))
        if metric > best_score:
            best_score,best_epoch = metric,epoch
            save(model.state_dict(),best)
        save(dict(signature=signature,model=model.state_dict(),optimizer=opt.state_dict(),
                  schedule=schedule.state_dict(),history=history,best_score=best_score,
                  best_epoch=best_epoch),last)
        if epoch==1 or epoch%5==0:
            print(f'Epoch {epoch} | loss {total/len(fit):.3f} | inner Macro-F1 {metric:.2%}')
    model.load_state_dict(torch.load(best,map_location=device,weights_only=True))
    p = predict(model,loader(outer),device,cfg.tta)
    assert p.shape == (len(outer),7) and np.allclose(p.sum(1),1)
    np.savez(directory/'heldout.npz', ids=np.array(ids)[outer], y=y[outer], p=p)
    return history,best_epoch,score(y[outer],p)
