import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "skyclass-dataset"
WORK = ROOT / "work"
N_CLASSES = 7


def macro(y, probs):
    return float(f1_score(y, probs.argmax(1), average="macro", labels=range(N_CLASSES), zero_division=0))


def collect(train_ids):
    voters = {}
    oof = WORK / "oof_vit_small_patch14_dinov2_448.npy"
    if oof.exists():
        voters["dino448_rgb"] = ("dino_frozen", np.load(oof), np.load(WORK / "hidden_vit_small_patch14_dinov2_448.npy"))
    views = WORK / "views" / "voters.npz"
    if views.exists():
        data = np.load(views)
        for key in data.files:
            if key.startswith("oof_"):
                name = key[4:]
                voters[f"dino224_{name}"] = ("dino_frozen", data[key], data[f"hidden_{name}"])
    for run in sorted((WORK / "runs").glob("*/")):
        if not (run / "hidden.npy").exists():
            continue
        ids = np.load(run / "oof_ids.npy", allow_pickle=True)
        assert (ids == train_ids).all(), run
        family = "dino_frozen" if "dino" in run.name else "finetuned"
        voters[run.name] = (family, np.load(run / "oof.npy"), np.load(run / "hidden.npy"))
    return voters


def majority(prob_list):
    votes = np.zeros_like(prob_list[0])
    for p in prob_list:
        votes[np.arange(len(p)), p.argmax(1)] += 1
    mean = np.mean(prob_list, axis=0)
    return votes + mean * 1e-3


def family_mean(voters, names):
    families = {}
    for n in names:
        families.setdefault(voters[n][0], []).append(n)
    oof = np.mean([np.mean([voters[n][1] for n in fam], axis=0) for fam in families.values()], axis=0)
    hidden = np.mean([np.mean([voters[n][2] for n in fam], axis=0) for fam in families.values()], axis=0)
    return oof, hidden


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="ensemble_all")
    parser.add_argument("--min-f1", type=float, default=0.90)
    parser.add_argument("--exclude", nargs="*", default=[])
    args = parser.parse_args()

    manifest = pd.read_csv(DATA / "manifest.csv")
    train = manifest[manifest.split == "train"]
    y = train.label.astype(int).to_numpy()
    hidden_ids = manifest.image_id[manifest.split.isin(["validation", "test"])].to_numpy()
    voters = collect(train.image_id.to_numpy())
    dropped = {n: round(macro(y, v[1]), 4) for n, v in voters.items() if n in args.exclude or macro(y, v[1]) < args.min_f1}
    voters = {n: v for n, v in voters.items() if n not in dropped}
    names = list(voters)

    report = {"einzeln": {n: round(macro(y, voters[n][1]), 4) for n in names}, "weggelassen": dropped}
    all_oof = [voters[n][1] for n in names]
    report["soft_vote_alle"] = round(macro(y, np.mean(all_oof, axis=0)), 4)
    report["mehrheit_alle"] = round(macro(y, majority(all_oof)), 4)
    fam_oof, fam_hidden = family_mean(voters, names)
    report["soft_vote_familien_gleich"] = round(macro(y, fam_oof), 4)
    report["weglassen"] = {
        n: round(macro(y, np.mean([voters[m][1] for m in names if m != n], axis=0)) - report["soft_vote_alle"], 4)
        for n in names
    }
    best = max(
        (c for k in range(2, len(names) + 1) for c in combinations(names, k)),
        key=lambda c: macro(y, np.mean([voters[n][1] for n in c], axis=0)),
    ) if len(names) <= 12 else tuple(names)
    report["beste_teilmenge_optimistisch"] = {"stimmen": list(best), "macro_f1": round(macro(y, np.mean([voters[n][1] for n in best], axis=0)), 4)}

    choice = {"soft_vote_alle": np.mean([voters[n][2] for n in names], axis=0),
              "soft_vote_familien_gleich": fam_hidden}
    pick = max(choice, key=lambda k: report[k])
    pick_oof = np.mean(all_oof, axis=0) if pick == "soft_vote_alle" else fam_oof
    report["gewaehlt"] = pick
    report["fehler"] = int((pick_oof.argmax(1) != y).sum())
    report["f1_pro_klasse"] = np.round(f1_score(y, pick_oof.argmax(1), average=None, labels=range(N_CLASSES)), 3).tolist()
    report["konfusion"] = confusion_matrix(y, pick_oof.argmax(1), labels=range(N_CLASSES)).tolist()
    print(json.dumps(report, indent=1, ensure_ascii=False))

    out = WORK / "submissions"
    out.mkdir(parents=True, exist_ok=True)
    submission = pd.DataFrame({"image_id": hidden_ids, "prediction": choice[pick].argmax(1)})
    assert len(submission) == 352 and submission.prediction.between(0, N_CLASSES - 1).all()
    submission.to_csv(out / f"{args.out}.csv", index=False)
    np.save(out / f"{args.out}_hidden.npy", choice[pick])
    (out / f"{args.out}.json").write_text(json.dumps({"stimmen": names, **report}, indent=1, ensure_ascii=False))
    print("geschrieben:", out / f"{args.out}.csv", submission.prediction.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
