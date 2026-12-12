"""LightningChart dashboard of the SkyClass training results.

Four panels:
  1. check accuracy per epoch for every fine-tune run (mean over the finished folds)
  2. F1 per cloud class for each model
  3. overall comparison: cross-validation Macro-F1 / accuracy and leaderboard score
  4. confusion matrix of the best cross-validated model

The license key is read from .lightningchart_key (or the LIGHTNINGCHART_KEY environment variable),
never from the code, so it stays out of git. The chart embeds the key, so the HTML it writes
(runs/lc_dashboard.html) is git-ignored; commit a screenshot instead.

  python code/lc_dashboard.py --runs runs                # opens the dashboard in the browser
"""
import argparse, glob, json, os, re
import numpy as np
import lightningchart as lc
from lightningchart.instance import create_html

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--key_file", default=".lightningchart_key")
ap.add_argument("--html", default="runs/lc_dashboard.html")
ap.add_argument("--no_open", action="store_true")
a = ap.parse_args()

key = os.environ.get("LIGHTNINGCHART_KEY") or (open(a.key_file).read().strip() if os.path.exists(a.key_file) else None)
if key:
    lc.set_license(key)
else:
    print("no license key found: the chart may show a license notice")

CLASSES = ["Clear sky", "Cumulonimbus / Nimbostratus", "Cumulus", "Stratocumulus / Altostratus",
           "Stratus", "Cirrostratus / Cirrus", "Altocumulus / Cirrocumulus"]
SHORT = ["Clear", "Cb/Ns", "Cu", "Sc/As", "St", "Cs/Ci", "Ac/Cc"]
NAMES = {"ft_dinov2b": "DINOv2-B fine-tune", "ft_convnext_s": "ConvNeXt-S fine-tune"}
LEADERBOARD = {"baseline + DINOv2 (v1)": 95.79, "+ ConvNeXt fold 1 (v2)": 95.91}  # validation Macro-F1, %

# ---- collect data
models = {}  # name -> results dict with acc, macro_f1, per_class_f1, confusion
b = json.load(open(f"{a.runs}/baseline/results.json"))
models["Frozen features + LogReg"] = b["results"][b["best"]]
curves = {}
for run in sorted(glob.glob(f"{a.runs}/ft_*/")):
    tag = os.path.basename(run.rstrip("/"))
    if os.path.exists(f"{run}results.json"):
        models[NAMES.get(tag, tag)] = json.load(open(f"{run}results.json"))
    log = f"{run}train.log"
    if os.path.exists(log):
        acc = {}
        for m in re.finditer(r"fold (\d) ep +(\d+)/(\d+) .*?check acc ([\d.]+)", open(log).read()):
            acc.setdefault(int(m[1]), {})[int(m[2])] = float(m[4]) * 100  # last value wins (restarts)
        if acc:
            n = min(max(v) for v in acc.values())
            curves[NAMES.get(tag, tag)] = (np.arange(1, n + 1), np.array([[f[e] for e in range(1, n + 1)] for f in acc.values() if len(f) >= n]).mean(0), len(acc))

# ---- dashboard
dash = lc.Dashboard(columns=2, rows=2, theme=lc.Themes.Light)

c1 = dash.ChartXY(0, 0, title="Check accuracy per epoch (mean over folds)")
c1.get_default_x_axis().set_title("epoch")
c1.get_default_y_axis().set_title("accuracy %")
for name, (x, y, nf) in curves.items():
    s = c1.add_line_series()
    s.set_name(f"{name} ({nf} fold{'s' if nf > 1 else ''})")
    s.add(x.tolist(), y.tolist())
c1.add_legend()

c2 = dash.BarChart(1, 0, title="F1 per cloud class (5-fold cross-validation)")
c2.set_data_grouped(SHORT, [{"subCategory": n, "values": [round(r["per_class_f1"][c] * 100, 1) for c in CLASSES]}
                            for n, r in models.items()])
c2.set_value_labels(precision=0)

c3 = dash.BarChart(0, 1, title="Macro-F1 %: cross-validation and leaderboard")
c3.set_data([{"category": n, "value": round(r["macro_f1"] * 100, 1)} for n, r in models.items()]
            + [{"category": f"Leaderboard {n}", "value": v} for n, v in LEADERBOARD.items()])
c3.set_value_labels(precision=1)
c3.set_sorting("disabled")

best = max(models, key=lambda n: models[n]["macro_f1"])
cm = np.array(models[best]["confusion"], float)
cm = cm / cm.sum(1, keepdims=True) * 100  # row-normalised: % of each true class
c4 = dash.ChartXY(1, 1, title=f"Confusion matrix, {best} (% of true class; x = predicted, y = true)")
h = c4.add_heatmap_grid_series(columns=7, rows=7)
h.set_start(0, 0).set_end(7, 7)
h.invalidate_intensity_values(cm.T.tolist())  # data_order "columns": [predicted][true]
h.set_palette_coloring([{"value": 0, "color": lc.Color(255, 255, 255)}, {"value": 15, "color": lc.Color(255, 190, 120)},
                        {"value": 100, "color": lc.Color(30, 80, 160)}])
c4.get_default_x_axis().set_title("predicted: " + " · ".join(f"{i}={s}" for i, s in enumerate(SHORT)))
c4.get_default_y_axis().set_title("true class")

os.makedirs(os.path.dirname(a.html) or ".", exist_ok=True)
open(a.html, "w").write(create_html(dash.instance.items))
print(f"wrote {a.html} (contains the license key: do not commit)")
if not a.no_open:
    dash.open(method="browser")
