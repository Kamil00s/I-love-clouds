# I-love-clouds
Hackaton tu berlin

## Preprocessing

[Experiment guide and AI contributions](experiments/README.md)

From the repository root, install Pillow 9.1 or newer in your Python environment
and run the default command. The second command builds an optional comparison set.

```sh
python src/preprocessing.py
python src/preprocessing.py --size 384 --trim 5
```

The script reads `skyclass-dataset/` and writes RGB PNGs under
`data/processed/rgb_384_trim0/images/` by default. It composites transparent
pixels onto black and resizes the full square. The optional command masks the
outer 5% of the radius and writes to `rgb_384_trim5/`. Rerunning the same
settings replaces that version. Each version includes the original manifest,
class names and submission template. Generated files are ignored by Git.

To use the baseline in the starter notebook, set
`DATA_DIR = Path.cwd() / "data/processed/rgb_384_trim0"` before reading the
manifest. In `load_images`, change the last array dimension from 4 to 3
and use `image.convert("RGB")`. Rerun the loader.

Keep random augmentation in the training loader and choose normalization
when you select a model. Compare variants on the same held-out subset of
labeled training images using Macro-F1.

## Scikit-learn baseline

With NumPy, Pillow, scikit-learn and Matplotlib installed, open
[the experiment notebook](experiments/01_sklearn.ipynb) or run
`python src/sklearn_baseline.py` from the repository root.
The script extracts color and texture statistics from labeled images only.
It writes five-fold Macro-F1 scores and held-out predictions with image IDs
and fold assignments to `experiments/results/rgb_384_trim0/`.
Rerunning replaces the CSVs for that dataset. Use the same image order
and seed for comparisons. These folds stratify by class only, so related
camera frames could occur in different folds.

## Neural comparison

[Experiment 11](experiments/11_neural_comparison.ipynb) compares a feature MLP
and a small image CNN with and without near-white pixel handling. Use PyTorch,
Pillow, NumPy, SciPy, scikit-learn, Matplotlib, joblib and threadpoolctl.
Generate both source folders and keep the fold assignments from experiment 05.

```sh
python src/preprocessing.py --size 384
python src/preprocessing.py --size 769
python -m src.neural_comparison
```

Open notebook 11 to plot results. It can also run the training directly.
The local CPU benchmark uses a fixed 96 px CNN grid and a fixed 192 px MLP
feature grid. For a separate higher-resolution run on a CUDA machine use
`python -m src.neural_comparison --model cnn --device cuda --size 192 --epochs 30`
and set SIZE and EPOCHS in the notebook to match. Source PNGs stay unchanged.
The probability files under `experiments/results/neural_comparison/` are
held-out training predictions. They are unsuitable for leaderboard upload.

## Sami’s image views and feature comparison

[Experiment 14](experiments/14_sami_integration.ipynb) compares Sami’s handcrafted
descriptors with experiment 09 using the grouped folds from 05. Use the original
RGBA images, the 384 px RGB folder and experiment 05 predictions. The first run
caches features locally. Use refresh=True after changing the data or features.

Sami’s views.py and hand_features.py are adapted under src/sami. The CNN adapter
uses our residual network. Try a short CPU check from the project root.

```sh
python -m src.sami.train --view kontrast --smoke
```

For a full run omit --smoke and choose --device cuda on an available GPU.
Views are rgb, blaurot, kontrast, hsv and textur. For inference in notebook 13,
set RUN to sami_224 or sami_384 and VARIANT to the view name. The original
baseline/train.py, baseline/features.py, weights and work directory were
absent from the shared folder, so this does not reproduce Sami’s neural ensemble.

## Frozen DINOv2 experiments

Run [15](experiments/15_dinov2_optimization.ipynb) before
[16](experiments/16_dinov2_base.ipynb) in the project environment with
`transformers==4.57.6` and `safetensors`. These use original SkyClass data,
both RGB datasets, experiment 05 folds and experiment 14 features.
The notebooks download public weights if missing. The Base extractor uses
CUDA, Apple MPS or CPU and skips completed orientations in data/processed/dino16.
Use a fresh cache when changing weights, images or preprocessing.

Experiment 16 writes separate four- and eight-orientation results under
experiments/results/dino16. Compare their pooled grouped Macro-F1 and fold
scores before choosing a CSV. Official validation and test images are used
only for inference. Re-running these notebooks does not upload predictions.

## 20 · High-resolution multi-view DINOv2

[Notebook 20](experiments/20_high_resolution_multiview.ipynb) compares the six
224 px views with 448 px versions and evaluates three replacements or blends
for the experiment 18 selected model. Run after experiments 05, 15 and 18.
The 769 px RGB source and DINO Small weights must be available locally.

For the optional eight-orientation run, execute
`bash scripts/nebius20.sh USER@HOST` from the Mac project root. This requires
SSH access to the assigned GPU and the team's Python environment at
`~/hackathon/bin/python`. The script sends about 610 MB of RGB data,
weights, Python modules and saved reference results to a fresh remote
directory. It uses the login shell's GPU assignment. Keep the terminal
open until results have returned. If disconnected, use the printed directory
on the server to resume with `bash src/nebius20_run.sh`. Previously completed
views are cached. Files remain on the server for recovery.

Results and verified CSVs are under `experiments/results/highres20/` and
`experiments/submissions/highres20/` locally. The server run uses the suffix
`_tta`. Neither command submits to the competition.
