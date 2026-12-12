# I-love-clouds

TU Berlin cloud classification hackathon.

## Train ResNet-50 and generate a submission

Run these commands from the repository root.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
TORCH_HOME=.venv/torch-cache .venv/bin/python train_clouds.py \
  --architecture resnet50 --train-all --epochs 12 --output-dir cloud-model/resnet50
```

This run fine-tunes ImageNet-pretrained ResNet-50 on all 1,381 images in the
organizers' labeled training split. It uses class-weighted cross-entropy and
saves the checkpoint from the final epoch. The first run downloads pretrained
weights into the cache above if needed. The script automatically selects CUDA,
Apple Metal (MPS), or CPU.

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
