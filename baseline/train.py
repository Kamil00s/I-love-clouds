import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "skyclass-dataset"
N_CLASSES = 7


def load_all(paths, size):
    out = np.empty((len(paths), size, size, 3), dtype=np.uint8)
    for i, path in enumerate(paths):
        rgba = np.asarray(Image.open(DATA / path).convert("RGBA"))
        rgb = rgba[..., :3].copy()
        rgb[rgba[..., 3] == 0] = 0
        out[i] = np.asarray(Image.fromarray(rgb).resize((size, size), Image.LANCZOS))
    return torch.from_numpy(out).permute(0, 3, 1, 2).contiguous()


def circle_mask(size, device):
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, size, device=device), torch.linspace(-1, 1, size, device=device), indexing="ij")
    return ((xx ** 2 + yy ** 2) <= 1.0).float()


def augment(x, mask, jitter=0.1, saturation=0.0):
    b = x.shape[0]
    angle = torch.rand(b, device=x.device) * 2 * math.pi
    flip = torch.where(torch.rand(b, device=x.device) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.zeros(b, 2, 3, device=x.device)
    theta[:, 0, 0], theta[:, 0, 1] = cos * flip, -sin
    theta[:, 1, 0], theta[:, 1, 1] = sin * flip, cos
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    brightness = 1 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 2 * jitter
    contrast = 1 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 2 * jitter
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - mean) * contrast + mean) * brightness
    if saturation > 0:
        gray = x.mean(dim=1, keepdim=True)
        sat = 1 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 2 * saturation
        x = (x - gray) * sat + gray
    return x.clamp(0, 1) * mask


def dihedral(x):
    views = []
    for flip in (False, True):
        base = torch.flip(x, dims=[3]) if flip else x
        for k in range(4):
            views.append(torch.rot90(base, k, dims=[2, 3]))
    return views


def build_model(name, size):
    kwargs = {"img_size": size} if any(t in name for t in ("vit", "eva", "deit", "swin")) else {}
    return timm.create_model(name, pretrained=True, num_classes=N_CLASSES, drop_path_rate=0.1, **kwargs)


@torch.no_grad()
def predict(model, images, idx, norm, device, batch):
    model.eval()
    probs = []
    for start in range(0, len(idx), batch):
        x = images[idx[start:start + batch]].to(device).float() / 255.0
        acc = 0
        for view in dihedral(x):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                acc = acc + model(norm(view)).float().softmax(1)
        probs.append((acc / 8).cpu())
    return torch.cat(probs).numpy()


def train_fold(args, images, labels, train_idx, device, mask, norm, class_w):
    model = build_model(args.model, args.size).to(device).to(memory_format=torch.channels_last)
    head = set(id(p) for p in model.get_classifier().parameters())
    groups = [
        {"params": [p for p in model.parameters() if id(p) not in head], "lr": args.lr},
        {"params": [p for p in model.parameters() if id(p) in head], "lr": args.lr * 10},
    ]
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    steps_per_epoch = math.ceil(len(train_idx) / args.batch)
    total = steps_per_epoch * args.epochs
    warmup = steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    ema = timm.utils.ModelEmaV3(model, decay=args.ema) if args.ema > 0 else None
    y_all = torch.from_numpy(labels).long()
    for epoch in range(args.epochs):
        model.train()
        perm = np.random.permutation(train_idx)
        seen, loss_sum = 0, 0.0
        for start in range(0, len(perm), args.batch):
            idx = perm[start:start + args.batch]
            if len(idx) < 2:
                continue
            x = images[idx].to(device, non_blocking=True).float() / 255.0
            x = norm(augment(x, mask, args.jitter, args.saturation)).contiguous(memory_format=torch.channels_last)
            y = y_all[idx].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = F.cross_entropy(logits.float(), y, weight=class_w, label_smoothing=args.smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(model)
            seen += len(idx)
            loss_sum += loss.item() * len(idx)
        print(f"  epoch {epoch + 1}/{args.epochs} loss {loss_sum / max(seen, 1):.4f}", flush=True)
    return ema.module if ema is not None else model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="convnext_small.fb_in22k_ft_in1k_384")
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--smoothing", type=float, default=0.1)
    parser.add_argument("--ema", type=float, default=0.998)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--only-folds", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--extra", default=None)
    parser.add_argument("--jitter", type=float, default=0.1)
    parser.add_argument("--saturation", type=float, default=0.0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    manifest = pd.read_csv(DATA / "manifest.csv")
    t0 = time.time()
    images = load_all(manifest.path, args.size).pin_memory()
    print(f"loaded {len(images)} images at {args.size}px in {time.time() - t0:.0f}s", flush=True)

    train_mask = (manifest.split == "train").to_numpy()
    hidden_idx = np.where(manifest.split.isin(["validation", "test"]).to_numpy())[0]
    train_idx_all = np.where(train_mask)[0]
    labels = np.full(len(manifest), -1, dtype=np.int64)
    labels[train_mask] = manifest.label[train_mask].astype(int).to_numpy()

    extra_idx = np.array([], dtype=np.int64)
    if args.extra:
        pseudo = pd.read_csv(args.extra)
        pos = manifest.reset_index().set_index("image_id").loc[pseudo.image_id, "index"].to_numpy()
        labels[pos] = pseudo.prediction.to_numpy()
        extra_idx = pos
        print(f"added {len(extra_idx)} pseudo-labeled images", flush=True)

    probe = build_model(args.model, args.size)
    cfg = timm.data.resolve_data_config({}, model=probe)
    del probe
    mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)
    norm = lambda x: (x - mean) / std
    mask = circle_mask(args.size, device)

    y_train = labels[train_idx_all]
    counts = np.bincount(np.concatenate([y_train, labels[extra_idx]]), minlength=N_CLASSES)
    class_w = torch.tensor((counts.sum() / (N_CLASSES * counts)) ** 0.5, dtype=torch.float32, device=device)

    run = ROOT / "work" / "runs" / f"{args.model.split('.')[0]}_{args.size}{args.tag}_s{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(args), indent=2))

    oof = np.zeros((len(train_idx_all), N_CLASSES))
    hidden = np.zeros((len(hidden_idx), N_CLASSES))
    folds = list(StratifiedKFold(args.folds, shuffle=True, random_state=args.seed).split(train_idx_all, y_train))
    if args.only_folds:
        folds = folds[:args.only_folds]
    done = np.zeros(len(train_idx_all), dtype=bool)
    for k, (tr, va) in enumerate(folds):
        t0 = time.time()
        print(f"fold {k + 1}/{len(folds)}", flush=True)
        fit_idx = np.concatenate([train_idx_all[tr], extra_idx])
        model = train_fold(args, images, labels, fit_idx, device, mask, norm, class_w)
        oof[va] = predict(model, images, train_idx_all[va], norm, device, args.batch * 2)
        hidden += predict(model, images, hidden_idx, norm, device, args.batch * 2) / len(folds)
        done[va] = True
        f1 = f1_score(y_train[va], oof[va].argmax(1), average="macro", labels=range(N_CLASSES), zero_division=0)
        print(f"fold {k + 1} macro-F1 {f1:.4f} ({time.time() - t0:.0f}s)", flush=True)
        del model
        torch.cuda.empty_cache()

    pred = oof[done].argmax(1)
    score = f1_score(y_train[done], pred, average="macro", labels=range(N_CLASSES), zero_division=0)
    per_class = f1_score(y_train[done], pred, average=None, labels=range(N_CLASSES), zero_division=0)
    report = {
        "macro_f1": round(float(score), 4),
        "per_class_f1": [round(float(v), 3) for v in per_class],
        "confusion": confusion_matrix(y_train[done], pred, labels=range(N_CLASSES)).tolist(),
    }
    print(json.dumps(report), flush=True)
    (run / "report.json").write_text(json.dumps(report, indent=2))
    np.save(run / "oof.npy", oof)
    np.save(run / "oof_ids.npy", manifest.image_id.to_numpy()[train_idx_all])
    np.save(run / "hidden.npy", hidden)
    submission = pd.DataFrame({"image_id": manifest.image_id.to_numpy()[hidden_idx], "prediction": hidden.argmax(1)})
    assert len(submission) == 352 and submission.prediction.between(0, N_CLASSES - 1).all()
    submission.to_csv(run / "submission.csv", index=False)
    print("wrote", run / "submission.csv", flush=True)


if __name__ == "__main__":
    main()
