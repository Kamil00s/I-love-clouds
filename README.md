# I-love-clouds
Hackaton tu berlin

## Preprocessing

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
