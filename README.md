# I-love-clouds

TU Berlin cloud classification hackathon.

## Full pipeline: preprocessing + ResNet

Run these commands from the repository root.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 1. Preprocess the images (writes data/processed/rgb_384_trim0/)
.venv/bin/python src/preprocessing.py

# 2. Train on the preprocessed images with a 20% holdout to measure local Macro-F1
.venv/bin/python train_clouds.py --data-dir data/processed/rgb_384_trim0 \
  --output-dir cloud-model/resnet18_trim0

# 3. Train the final model on all labelled images and write the submission
TORCH_HOME=.venv/torch-cache .venv/bin/python train_clouds.py \
  --data-dir data/processed/rgb_384_trim0 \
  --architecture resnet50 --train-all --epochs 12 --output-dir cloud-model/resnet50
```

To compare preprocessing variants, build another version (for example
`python src/preprocessing.py --trim 5`) and repeat step 2 with
`--data-dir data/processed/rgb_384_trim5`. Keep the model, seed and epochs fixed
so that only the preprocessing changes.

## Preprocessing

From the repository root, install the packages in `requirements.txt`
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

### Sun, obstruction and cloud-map options

```sh
python src/preprocessing.py --sun-mask --static-mask --cloud-map --preview 8
```

This writes `data/processed/rgb_384_trim0_sun_static/`. The flags can be used
separately and the folder name lists the ones used.

| Flag | Effect |
|---|---|
| `--sun-mask` | Covers the sun and its glare with a black disk. The sun is the largest smooth, saturated blob, and it is masked only when the sky beyond the glare is partly blue, so overcast images are left alone. |
| `--static-mask` | Blacks out the rod and mast that appear in every image, found from the mean of the whole dataset. |
| `--cloud-map` | Saves a grayscale cloudiness map per image under `cloud/images/` from the red/blue ratio (black = blue sky, white = cloud). |
| `--preview K` | Saves `preview.png` with K before/after pairs. `mask_stats.csv` lists the masked share of each image. |

Train with the cloud map as a 4th input channel:

```sh
.venv/bin/python train_clouds.py --data-dir data/processed/rgb_384_trim0_sun_static \
  --cloud-channel --output-dir cloud-model/r18_sunstatic_cloud
```

`preprocessing.ipynb` walks through each step and checks whether the cloud map
separates clear sky from skies with a few clouds. Run it after building the
folder above, and restart the kernel after changing `src/preprocessing.py`.

To use the baseline in the starter notebook, set
`DATA_DIR = Path.cwd() / "data/processed/rgb_384_trim0"` before reading the
manifest. In `load_images`, change the last array dimension from 4 to 3
and use `image.convert("RGB")`. Rerun the loader.

Keep random augmentation in the training loader and choose normalization
when you select a model. Compare variants on the same held-out subset of
labeled training images using Macro-F1.

## Train ResNet-50 and generate a submission

```sh
TORCH_HOME=.venv/torch-cache .venv/bin/python train_clouds.py \
  --architecture resnet50 --train-all --epochs 12 --output-dir cloud-model/resnet50
```

This run fine-tunes ImageNet-pretrained ResNet-50 on all 1,381 images in the
organizers' labeled training split. It uses class-weighted cross-entropy and
saves the checkpoint from the final epoch. The first run downloads pretrained
weights into the cache above if needed. The script automatically selects CUDA,
Apple Metal (MPS), or CPU. Add `--data-dir data/processed/rgb_384_trim0` to
train on the preprocessed images instead of the raw dataset.

The run writes these files under `cloud-model/resnet50/`.

| File | Contents |
|---|---|
| `final.pt` | ResNet-50 checkpoint from the final epoch |
| `metrics.json` | Training image count and loss by epoch |
| `submission.csv` | One prediction per official validation and test image |

Upload `cloud-model/resnet50/submission.csv` in your team's competition workspace
to get the official validation macro-F1. Regenerate predictions from the saved
checkpoint with this command.

```sh
.venv/bin/python train_clouds.py --checkpoint cloud-model/resnet50/final.pt \
  --output-dir cloud-model/resnet50
```

Running the script with its original defaults trains ResNet-18 with a
stratified 20% holdout and saves the checkpoint selected by local macro-F1.
