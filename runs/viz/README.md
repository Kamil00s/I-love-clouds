# Visualisations: the team's best model (97.72%)

![SkyClass best model](skyclass_best_model.png)

`index.html` is the interactive version (hover for exact values, a table view for the class chart, light and dark mode).
Open it through a local server so it can load `data.json`:

```sh
cd runs/viz && python -m http.server 8000   # then open http://localhost:8000
```

- **How we got to 97.72%:** every team upload on the validation leaderboard and the best score so far.
- **What the best model is:** the recipe from `submissions/README.md` (sami/experiments).
- **Predictions per class:** share of the 352 val/test predictions next to the training class shares.
- **Agreement:** best model vs. our leak-free ensemble (`submission_ensemble_v3pre.csv`, 96.75%): 340 of 352 images.

The local version also shows example photos per class; the photos come from the dataset and are not committed.
The best model's own per-class accuracy needs its out-of-fold predictions, which are not in the repo.
