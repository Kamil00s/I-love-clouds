"""Check that a finished fine-tuning fold ran correctly and that nothing is lost.

  python code/verify_fold.py --run ~/skyclass/runs/ft_dinov2b --data ~/skyclass/data --log ~/skyclass/runs/ft_dinov2b.log [--fold k]
Without --fold, every fold that has output files is checked. Prints PASS / WARN / FAIL lines.
"""
import argparse, csv, json, os, re, sys
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(__file__))
from baseline import dup_groups

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--log", required=True)
ap.add_argument("--fold", type=int)
a = ap.parse_args()

args = json.load(open(f"{a.run}/args.json"))
rows = list(csv.DictReader(open(f"{a.data}/manifest.csv")))
lab = np.array([int(r["label"]) if r["label"] else -1 for r in rows])
tr = lab >= 0
# folds come from the original labels; scoring uses the reviewed labels if the run used them
groups_src = lab[tr].copy()
if args.get("label_fixes"):
    idmap = {r["image_id"]: n for n, r in enumerate(r_ for r_, t in zip(rows, tr) if t)}
    fixed = lab[tr].copy()
    for f in csv.DictReader(open(args["label_fixes"])):
        fixed[idmap[f["image_id"]]] = int(f["label"])
else:
    fixed = lab[tr].copy()
y = groups_src
n_test = int((~tr).sum())
groups = dup_groups([f"{a.data}/{r['path']}" for r in rows])[tr]
folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(np.zeros(len(y)), y, groups))
y = fixed
log = open(a.log).read()
bad = 0


def say(level, msg):
    global bad
    bad += level == "FAIL"
    print(f"{level:4s} {msg}", flush=True)


# global checks (same every time)
cover = np.concatenate([v for _, v in folds])
say("PASS" if len(cover) == len(y) == len(set(cover)) else "FAIL",
    f"folds cover every labeled image exactly once ({len(set(cover))}/{len(y)})")
leak = sum(len(set(groups[t]) & set(groups[v])) for t, v in folds)
say("PASS" if leak == 0 else "FAIL", f"no near-duplicate group in both train and check of a fold (shared groups: {leak})")
for pat in ("Traceback", "Error", "Killed", "out of memory", "nan"):
    if re.search(pat, log, re.I if pat != "Error" else 0):
        say("FAIL", f"log contains '{pat}'")

todo = [a.fold] if a.fold is not None else [k for k in range(5) if os.path.exists(f"{a.run}/oof_fold{k}.npy")]
for k in todo:
    _, vai = folds[k]
    print(f"--- fold {k} ---")
    for name, n in ((f"oof_fold{k}.npy", len(vai)), (f"test_fold{k}.npy", n_test)):
        p = f"{a.run}/{name}"
        if not os.path.exists(p):
            say("FAIL", f"{name} missing")
            continue
        P = np.load(p)
        ok = P.shape == (n, 7) and np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-3)
        say("PASS" if ok else "FAIL", f"{name}: shape {P.shape} (expected {(n, 7)}), finite, rows sum to 1")
        used = len(set(P.argmax(1)))
        say("PASS" if used == 7 else "WARN", f"{name}: predicts {used}/7 classes")
    if not os.path.exists(f"{a.run}/oof_fold{k}.npy"):
        continue
    P = np.load(f"{a.run}/oof_fold{k}.npy")
    m = y[vai] >= 0
    yv, pv = y[vai][m], P.argmax(1)[m]
    acc, f1 = accuracy_score(yv, pv), f1_score(yv, pv, average="macro")
    rec = [(pv[yv == c] == c).mean() for c in range(7)]
    if args.get("label_fixes"):
        yo = groups_src[vai]
        say("PASS", f"accuracy against ORIGINAL labels {accuracy_score(yo, P.argmax(1)):.4f} (reviewed labels below)")
    say("PASS" if acc > 0.85 else "WARN", f"accuracy {acc:.4f}, macro F1 {f1:.4f} (recomputed from saved predictions)")
    say("PASS" if min(rec) > 0.6 else "WARN", "recall per class " + " ".join(f"{c}:{r:.2f}" for c, r in enumerate(rec)))
    eps = [e for e in re.findall(rf"fold {k} ep\s+(\d+)/(\d+) loss ([\d.]+) check acc ([\d.]+)", log)
           if int(e[1]) == args["epochs"]]  # ignore smoke-test epochs
    say("PASS" if len(eps) == args["epochs"] else "FAIL", f"{len(eps)}/{args['epochs']} epochs in log")
    if eps:
        l0, l1 = float(eps[0][2]), float(eps[-1][2])
        say("PASS" if l1 < l0 else "FAIL", f"loss fell {l0:.3f} -> {l1:.3f}")
        last_noTTA = float(eps[-1][3])
        say("PASS" if acc >= last_noTTA - 0.01 else "WARN",
            f"8x TTA {acc:.4f} vs last epoch without TTA {last_noTTA:.4f}")
        tail = [float(e[3]) for e in eps[-5:]]
        say("WARN" if tail[-1] > max(tail[:-1]) + 0.005 else "PASS",
            f"last 5 epochs check acc {tail} ({'still rising: more epochs may help' if tail[-1] > max(tail[:-1]) + 0.005 else 'plateaued'})")
    fin = re.findall(rf"fold {k} final \(EMA, 8x TTA\): acc ([\d.]+)", log)
    say("PASS" if fin and abs(float(fin[-1]) - acc) < 1e-3 else "FAIL", "accuracy in log matches saved file")

print(f"\nRESULT: {'OK' if bad == 0 else f'{bad} FAIL'}", flush=True)
