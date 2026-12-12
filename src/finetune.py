"""SkyClass fine-tuning: full fine-tune of a pretrained backbone, 5-fold CV, ensemble + TTA.

Run on the Spark (inside tmux):
  python code/finetune.py --data ~/skyclass/data --out ~/skyclass/runs/ft_dinov2b
Each fold saves oof_fold{k}.npy (out-of-fold logits) and test_fold{k}.npy (logits for the
352 unlabeled images); finished folds are skipped on restart. After the last fold the script
reports ensemble CV accuracy / macro F1 and writes submission.csv.

Memory: the GPU machine is shared (only ~10 GB were free), so we keep the footprint
small: bf16 autocast, gradient checkpointing, batch 16, images cached at training size.
"""
import argparse, csv, json, math, os, sys, time
import numpy as np
import torch, timm
import timm.optim, timm.utils, timm.data
import torch.nn.functional as Fn
import torchvision.transforms.v2.functional as TF
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

sys.path.insert(0, os.path.dirname(__file__))
from baseline import dup_groups  # same near-duplicate groups / folds as the baseline


def cache_images(paths, size, cache):
    if os.path.exists(cache):
        return np.load(cache)
    X = np.stack([np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.BICUBIC)) for p in paths])
    np.save(cache, X)
    return X


def to_tensor(xb, dev, mean, std):
    x = torch.from_numpy(xb).to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    return (x - mean) / std


def augment(x):
    """GPU batch augmentation. Sky is rotation invariant; colour is a real signal so jitter stays mild."""
    B = x.shape[0]
    out = []
    for i in range(B):
        xi = x[i]
        if torch.rand(1) < 0.5:
            xi = xi.flip(2)
        xi = TF.rotate(xi, float(torch.rand(1) * 360), interpolation=TF.InterpolationMode.BILINEAR)
        s = float(0.85 + 0.15 * torch.rand(1))  # mild zoom-in
        if s < 0.999:
            H = xi.shape[1]
            h = int(H * s)
            t, l = torch.randint(0, H - h + 1, (2,)).tolist()
            xi = TF.resized_crop(xi, t, l, h, h, [H, H], antialias=True)
        out.append(xi)
    x = torch.stack(out)
    b = 1 + 0.1 * (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 2  # brightness/contrast +-10% (normalised space)
    c = 0.1 * (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 2
    return x * b + c


@torch.no_grad()
def predict(model, X, dev, mean, std, bs, tta=True):
    model.eval()
    outs = []
    for k in range(0, len(X), bs):
        x = to_tensor(X[k:k + bs], dev, mean, std)
        views = [(f, r) for f in (False, True) for r in range(4)] if tta else [(False, 0)]
        acc = 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for f, r in views:
                xv = torch.rot90(x.flip(3) if f else x, r, (2, 3))
                acc = acc + Fn.softmax(model(xv).float(), 1)
        outs.append((acc / len(views)).cpu().numpy())
    return np.concatenate(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m")
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--layer_decay", type=float, default=0.75)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--max_steps", type=int, default=0, help="smoke test: stop each epoch after N steps")
    ap.add_argument("--label_fixes", help="CSV image_id,label from the label review; label -1 = drop the image")
    ap.add_argument("--pseudo", help="CSV image_id,label of confidently predicted unlabeled images to add to training")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=1)
    dev = "cuda"
    torch.manual_seed(0)

    rows = list(csv.DictReader(open(f"{a.data}/manifest.csv")))
    classes = json.load(open(f"{a.data}/classes.json"))
    paths = [f"{a.data}/{r['path']}" for r in rows]
    lab = np.array([int(r["label"]) if r["label"] else -1 for r in rows])
    tr_idx = np.where(lab >= 0)[0]
    te_idx = np.where(lab < 0)[0]
    groups = dup_groups(paths)
    # folds always come from the ORIGINAL labels, so every run is scored on the same split
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(np.zeros(len(tr_idx)), lab[tr_idx], groups[tr_idx]))
    y = lab[tr_idx].copy()
    pos = {rows[i]["image_id"]: n for n, i in enumerate(tr_idx)}
    if a.label_fixes:
        fixes = list(csv.DictReader(open(a.label_fixes)))
        for f in fixes:
            y[pos[f["image_id"]]] = int(f["label"])
        print(f"label fixes applied: {sum(int(f['label']) >= 0 for f in fixes)} changed, "
              f"{sum(int(f['label']) < 0 for f in fixes)} dropped", flush=True)
    ps_idx, ps_lab = np.zeros(0, int), np.zeros(0, int)
    if a.pseudo:
        idmap = {r["image_id"]: i for i, r in enumerate(rows)}
        ps = list(csv.DictReader(open(a.pseudo)))
        ps_idx = np.array([idmap[p["image_id"]] for p in ps], int)
        ps_lab = np.array([int(p["label"]) for p in ps], int)
        print(f"pseudo-labeled images available: {len(ps)}", flush=True)

    t = time.time()
    X = cache_images(paths, a.size, f"{os.path.dirname(a.out)}/cache_{a.size}.npy")
    print(f"images cached {X.shape} in {time.time() - t:.0f}s", flush=True)

    counts = np.bincount(y[y >= 0], minlength=7)
    cw = torch.tensor((counts.max() / counts) ** 0.5, dtype=torch.float32, device=dev)
    cw = cw / cw.mean()

    for k in [int(f) for f in a.folds.split(",")]:
        if os.path.exists(f"{a.out}/oof_fold{k}.npy"):
            print(f"fold {k} done, skipping", flush=True)
            continue
        tri, vai = folds[k]
        tri = tri[y[tri] >= 0]  # dropped labels never train
        # pseudo images join training unless a near-duplicate sits in this fold's check set
        keep = ~np.isin(groups[ps_idx], groups[tr_idx[vai]])
        model = timm.create_model(a.model, pretrained=True, num_classes=7, drop_path_rate=0.1,
                                  **({"img_size": a.size} if "dinov2" in a.model else {}))
        model.set_grad_checkpointing(True)
        model.to(dev)
        cfg = timm.data.resolve_data_config({}, model=model)
        mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
        std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
        opt = timm.optim.create_optimizer_v2(model, "adamw", lr=a.lr, weight_decay=0.05, layer_decay=a.layer_decay)
        steps_per_epoch = (len(tri) + int(keep.sum())) // a.bs if not a.max_steps else a.max_steps
        total = steps_per_epoch * a.epochs
        warm = steps_per_epoch * 2
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
        ema = timm.utils.ModelEmaV3(model, decay=0.998)

        Xtr = np.concatenate([X[tr_idx[tri]], X[ps_idx[keep]]])
        ytr = np.concatenate([y[tri], ps_lab[keep]])
        Xva, yva = X[tr_idx[vai]], y[vai]
        m = yva >= 0  # check images with a usable label
        print(f"\n=== fold {k}: train {len(tri)} + {int(keep.sum())} pseudo  check {len(vai)} ===", flush=True)
        for ep in range(a.epochs):
            model.train()
            t = time.time()
            perm = np.random.permutation(len(ytr))
            tot_loss = 0
            for s in range(steps_per_epoch):
                b = perm[s * a.bs:(s + 1) * a.bs]
                x = augment(to_tensor(Xtr[b], dev, mean, std))
                yt = torch.from_numpy(ytr[b]).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = Fn.cross_entropy(model(x).float(), yt, weight=cw, label_smoothing=0.1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                ema.update(model)
                tot_loss += loss.item()
            p = predict(ema.module, Xva, dev, mean, std, 32, tta=False).argmax(1)
            print(f"fold {k} ep {ep + 1:2d}/{a.epochs} loss {tot_loss / steps_per_epoch:.3f} "
                  f"check acc {accuracy_score(yva[m], p[m]):.3f} F1 {f1_score(yva[m], p[m], average='macro'):.3f} "
                  f"{time.time() - t:.0f}s  peak {torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)

        oof = predict(ema.module, Xva, dev, mean, std, 32, tta=True)
        print(f"fold {k} final (EMA, 8x TTA): acc {accuracy_score(yva[m], oof.argmax(1)[m]):.4f} "
              f"F1 {f1_score(yva[m], oof.argmax(1)[m], average='macro'):.4f}", flush=True)
        np.save(f"{a.out}/oof_notta_fold{k}.npy", predict(ema.module, Xva, dev, mean, std, 32, tta=False))
        np.save(f"{a.out}/test_fold{k}.npy", predict(ema.module, X[te_idx], dev, mean, std, 32, tta=True))
        np.save(f"{a.out}/oof_fold{k}.npy", oof)  # written last: marks the fold as done
        del model, ema, opt
        torch.cuda.empty_cache()

    if not all(os.path.exists(f"{a.out}/oof_fold{k}.npy") for k in range(5)):
        return
    oof = np.zeros((len(y), 7))
    for k, (_, vai) in enumerate(folds):
        oof[vai] = np.load(f"{a.out}/oof_fold{k}.npy")
    m = y >= 0
    pred = oof.argmax(1)
    res = dict(acc=round(accuracy_score(y[m], pred[m]), 4), macro_f1=round(f1_score(y[m], pred[m], average="macro"), 4),
               per_class_f1=dict(zip(classes, f1_score(y[m], pred[m], average=None).round(3).tolist())),
               confusion=confusion_matrix(y[m], pred[m]).tolist(), scored_images=int(m.sum()))
    json.dump(res, open(f"{a.out}/results.json", "w"), indent=1)
    print(f"\n=== 5-fold CV: acc {res['acc']}  macro F1 {res['macro_f1']} ===\nper-class F1 {res['per_class_f1']}\nconfusion:")
    for i, r in enumerate(res["confusion"]):
        print(f"  {i} {r}")
    test = np.mean([np.load(f"{a.out}/test_fold{k}.npy") for k in range(5)], 0)
    np.save(f"{a.out}/test_ensemble.npy", test)
    with open(f"{a.out}/submission.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "prediction"])
        for i, p in zip(te_idx, test.argmax(1)):
            w.writerow([rows[i]["image_id"], int(p)])
    print("wrote", f"{a.out}/submission.csv", flush=True)


if __name__ == "__main__":
    main()
