import argparse
import csv
import json
import os
import random
from pathlib import Path

import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18, resnet50


MODELS = {
    "resnet18": (resnet18, ResNet18_Weights.DEFAULT),
    "resnet50": (resnet50, ResNet50_Weights.DEFAULT),
}


class SkyImages(Dataset):
    def __init__(self, data_dir, rows, image_size, augment=False, cloud_channel=False):
        self.images = []
        self.clouds = []
        for row in rows:
            with Image.open(data_dir / row["path"]) as source:
                # Composite the area outside the fisheye view onto black.
                rgba = source.convert("RGBA")
                rgb = Image.new("RGB", rgba.size)
                rgb.paste(rgba, mask=rgba.getchannel("A"))
                self.images.append(rgb.resize((image_size, image_size), Image.Resampling.BILINEAR))
            if cloud_channel:
                # Red/blue cloudiness map from `src/preprocessing.py --cloud-map`.
                with Image.open(data_dir / "cloud" / row["path"]) as source:
                    cloud = source.convert("L").resize((image_size, image_size), Image.Resampling.BILINEAR)
                self.clouds.append(cloud)
        self.targets = [int(row["label"]) if row["label"] else -1 for row in rows]
        self.augment = augment
        self.jitter = transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        cloud = self.clouds[index] if self.clouds else None
        if self.augment:
            rotation = random.choice((
                None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                Image.Transpose.ROTATE_270,
            ))
            flip = random.random() < 0.5

            def move(picture):
                # Apply the same rotation and flip to the photo and its cloud map.
                if rotation is not None:
                    picture = picture.transpose(rotation)
                return picture.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else picture

            image = move(image)
            cloud = move(cloud) if cloud is not None else None
            # Colour jitter changes RGB only; the cloud map keeps its meaning.
            image = self.jitter(image)
        tensor = self.transform(image)
        if cloud is not None:
            cloud_tensor = (transforms.functional.to_tensor(cloud) - 0.5) / 0.5
            tensor = torch.cat([tensor, cloud_tensor])
        return tensor, self.targets[index]


def build_model(architecture, num_classes, pretrained, cloud_channel=False):
    constructor, weights = MODELS[architecture]
    model = constructor(weights=weights if pretrained else None)
    if cloud_channel:
        # Add a 4th input channel. Keep the pretrained RGB filters and start the new
        # channel from their average, so the network begins close to the RGB model.
        old = model.conv1
        model.conv1 = nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
        with torch.no_grad():
            model.conv1.weight[:, :3] = old.weight
            model.conv1.weight[:, 3:] = old.weight.mean(dim=1, keepdim=True)
    model.fc = nn.Sequential(nn.Dropout(0.20), nn.Linear(model.fc.in_features, num_classes))
    return model


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    predictions = []
    for images, _ in loader:
        images = images.to(device)
        # Average predictions across orientations of the circular image.
        probabilities = torch.stack([
            model(torch.rot90(images, turns, dims=(-2, -1))).softmax(dim=1)
            for turns in range(4)
        ]).mean(dim=0)
        predictions.extend(probabilities.argmax(dim=1).cpu().tolist())
    return predictions


def save_checkpoint(path, model, args, classes):
    temporary = path.with_suffix(".pt.tmp")
    torch.save({
        "architecture": args.architecture,
        "model_state": model.state_dict(),
        "classes": classes,
        "image_size": args.image_size,
        "cloud_channel": args.cloud_channel,
    }, temporary)
    temporary.replace(path)


def train(args, classes, rows, device):
    train_rows, holdout_loader = rows, None
    if not args.train_all:
        train_rows, holdout_rows = train_test_split(
            rows, test_size=0.20, random_state=args.seed, stratify=[row["label"] for row in rows],
        )
        holdout = SkyImages(args.data_dir, holdout_rows, args.image_size, cloud_channel=args.cloud_channel)
        holdout_loader = DataLoader(holdout, batch_size=args.batch_size)

    train_images = SkyImages(args.data_dir, train_rows, args.image_size, augment=True,
                             cloud_channel=args.cloud_channel)
    train_loader = DataLoader(train_images, batch_size=args.batch_size, shuffle=True)

    model = build_model(args.architecture, len(classes), pretrained=True,
                        cloud_channel=args.cloud_channel).to(device)
    class_ids = list(range(len(classes)))
    counts = torch.bincount(torch.tensor(train_images.targets), minlength=len(classes))
    weights = counts.float().rsqrt()
    criterion = nn.CrossEntropyLoss(
        weight=(weights / weights.mean()).to(device), label_smoothing=0.03,
    )
    backbone = [parameter for name, parameter in model.named_parameters() if not name.startswith("fc.")]
    model.requires_grad_(False)
    model.fc.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-4)
    warmup_epochs = min(2, args.epochs)
    history = []
    best_f1 = -1.0
    checkpoint_path = args.output_dir / ("final.pt" if args.train_all else "best.pt")
    holdout_count = len(holdout_loader.dataset) if holdout_loader is not None else 0
    print(
        f"Training {args.architecture} on {len(train_images)} images. Local holdout: {holdout_count} images.",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        if epoch == warmup_epochs + 1:
            model.requires_grad_(True)
            optimizer = torch.optim.AdamW([
                {"params": backbone, "lr": 1.5e-4},
                {"params": model.fc.parameters(), "lr": 5e-4},
            ], weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs - warmup_epochs, eta_min=1e-5,
            )

        model.train()
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        loss_total = torch.zeros((), device=device)
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_total += loss.detach() * len(labels)
        if epoch > warmup_epochs:
            scheduler.step()

        train_loss = loss_total.item() / len(train_images)
        history.append({"epoch": epoch, "train_loss": train_loss})
        progress = f"Epoch {epoch:2d}/{args.epochs} | loss {train_loss:.4f}"
        if holdout_loader is None:
            print(progress, flush=True)
            continue

        predictions = predict(model, holdout_loader, device)
        macro_f1 = f1_score(holdout.targets, predictions, labels=class_ids, average="macro", zero_division=0)
        history[-1]["local_macro_f1"] = macro_f1
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_epoch = epoch
            best_predictions = predictions
            save_checkpoint(checkpoint_path, model, args, classes)
        print(f"{progress} | local macro-F1 {macro_f1:.4f} | best {best_f1:.4f}", flush=True)

    metrics = {
        "architecture": args.architecture,
        "cloud_channel": args.cloud_channel,
        "seed": args.seed,
        "training_images": len(train_images),
        "holdout_images": holdout_count,
        "classes": classes,
        "history": history,
    }
    if holdout_loader is None:
        save_checkpoint(checkpoint_path, model, args, classes)
    else:
        report = classification_report(
            holdout.targets, best_predictions, labels=class_ids, target_names=classes, zero_division=0,
        )
        print(f"Best epoch: {best_epoch}\n{report}", flush=True)
        metrics.update({
            "best_epoch": best_epoch,
            "local_macro_f1": best_f1,
            "per_class_metrics": classification_report(
                holdout.targets, best_predictions, labels=class_ids, target_names=classes,
                zero_division=0, output_dict=True,
            ),
            "confusion_matrix": confusion_matrix(holdout.targets, best_predictions, labels=class_ids).tolist(),
        })
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return checkpoint_path


def write_submission(args, checkpoint_path, classes, hidden_rows, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["classes"] != classes:
        raise ValueError("The checkpoint's class order differs from classes.json.")
    cloud_channel = checkpoint.get("cloud_channel", False)
    model = build_model(checkpoint.get("architecture", "resnet18"), len(classes), pretrained=False,
                        cloud_channel=cloud_channel)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    images = SkyImages(args.data_dir, hidden_rows, checkpoint["image_size"], cloud_channel=cloud_channel)
    predictions = predict(model, DataLoader(images, batch_size=args.batch_size), device)
    output = args.output_dir / "submission.csv"
    with output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_id", "prediction"])
        writer.writerows((row["image_id"], label) for row, label in zip(hidden_rows, predictions, strict=True))
    print(f"Wrote {len(predictions)} predictions to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a sky classifier and create a submission.")
    parser.add_argument("--data-dir", type=Path, default=Path("skyclass-dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("cloud-model"))
    parser.add_argument("--checkpoint", type=Path, help="Generate a submission from this checkpoint.")
    parser.add_argument("--architecture", choices=MODELS, default="resnet18")
    parser.add_argument("--train-all", action="store_true", help="Train on all labeled images and save the final epoch.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--cloud-channel", action="store_true",
                        help="Add the red/blue cloud map (data-dir/cloud/, from preprocessing --cloud-map) as a 4th input channel.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.image_size) < 1:
        parser.error("--epochs, --batch-size, and --image-size must be positive.")

    devices = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    device = next(name for name, available in devices.items() if available) if args.device == "auto" else args.device
    if not devices[device]:
        parser.error(f"{device} is unavailable.")
    if device == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    print(f"Using {device}.", flush=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    classes = json.loads((args.data_dir / "classes.json").read_text())
    with (args.data_dir / "manifest.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    hidden = [row for row in rows if row["split"] in ("validation", "test")]
    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_path = train(args, classes, [row for row in rows if row["split"] == "train"], device)
    write_submission(args, checkpoint_path, classes, hidden, device)


if __name__ == "__main__":
    main()
