import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_DIR = BASE_DIR / "deepfashion_data"
IMG_ROOT_DIR = PROJECT_ROOT / "raw_datasets" / "DeepFashion" / "Img"
MODEL_DIR = BASE_DIR / "cnn_models"
MODEL_PATH = MODEL_DIR / "attribute_cnn.pt"
ATTRIBUTE_PATH = MODEL_DIR / "attribute_names.json"
EPOCHS = 10
BATCH_SIZE = 32
IMAGE_SIZE = 224
THRESHOLD = 0.5
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class DeepFashionAttrDataset(Dataset):
    """Read DeepFashion image paths and multi-label attributes from parsed JSON."""

    def __init__(self, json_path, img_dir, transform=None):
        self.json_path = Path(json_path)
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.samples, self.attribute_names = self._load_samples(self.json_path)

        if not self.samples:
            raise ValueError(f"No samples found in {self.json_path}")

        self.num_attributes = len(self.samples[0]["attributes"])
        for sample in self.samples:
            if len(sample["attributes"]) != self.num_attributes:
                raise ValueError(
                    f"Inconsistent attribute length in {self.json_path}: "
                    f"{sample['path']} has {len(sample['attributes'])}, expected {self.num_attributes}"
                )

        if not self.attribute_names:
            self.attribute_names = [f"attr_{index:03d}" for index in range(self.num_attributes)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image_path = self.img_dir / sample["path"]

        try:
            image = Image.open(image_path).convert("RGB")
        except FileNotFoundError as error:
            raise FileNotFoundError(f"Image not found: {image_path}") from error

        if self.transform:
            image = self.transform(image)

        labels = torch.tensor(sample["attributes"], dtype=torch.float32)
        return image, labels

    @staticmethod
    def _load_samples(json_path):
        with Path(json_path).open("r", encoding="utf-8") as file:
            raw_data = json.load(file)

        attribute_names = []
        if isinstance(raw_data, dict):
            attribute_names = raw_data.get("attribute_names") or raw_data.get("attributes_name") or []
            records = raw_data.get("samples") or raw_data.get("items") or raw_data.get("data")
            if records is None:
                records = [
                    {"path": image_path, **info}
                    for image_path, info in raw_data.items()
                    if isinstance(info, dict) and "attributes" in info
                ]
        elif isinstance(raw_data, list):
            records = raw_data
        else:
            raise ValueError(f"Unsupported JSON format: {json_path}")

        samples = []
        for record in records:
            if not isinstance(record, dict):
                continue

            image_path = record.get("path") or record.get("image_path") or record.get("img_path") or record.get("file_name")
            attributes = record.get("attributes")
            if image_path is None or attributes is None:
                continue

            samples.append(
                {
                    "path": str(image_path).replace("\\", "/"),
                    "attributes": DeepFashionAttrDataset._normalize_attributes(attributes),
                }
            )

        return samples, attribute_names

    @staticmethod
    def _normalize_attributes(attributes):
        normalized = []
        for value in attributes:
            number = float(value)
            normalized.append(1.0 if number > 0 else 0.0)
        return normalized


def validate_paths(data_dir, img_root_dir):
    train_json = data_dir / "train_parsed.json"
    val_json = data_dir / "val_parsed.json"
    missing = [path for path in [train_json, val_json, img_root_dir] if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "DeepFashion attribute training data is missing:\n"
            + "\n".join(f"  - {path}" for path in missing)
            + "\nPrepare train_parsed.json/val_parsed.json and set --img-root if your images are elsewhere."
        )


def build_transforms():
    train_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_transform, val_transform


def build_model(num_attributes):
    try:
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)
    except Exception as error:
        print(f"Warning: pretrained weights could not be loaded ({error}). Training from scratch.")
        model = models.mobilenet_v3_small(weights=None)

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_attributes)
    return model


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    exact_matches = 0
    label_matches = 0
    total_labels = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            predictions = (torch.sigmoid(outputs) >= THRESHOLD).float()

            running_loss += loss.item() * images.size(0)
            exact_matches += (predictions == labels).all(dim=1).sum().item()
            label_matches += (predictions == labels).sum().item()
            total_labels += labels.numel()

    dataset_size = len(loader.dataset)
    return {
        "loss": running_loss / dataset_size if dataset_size else 0.0,
        "exact_match": exact_matches / dataset_size if dataset_size else 0.0,
        "label_accuracy": label_matches / total_labels if total_labels else 0.0,
    }


def save_attribute_names(path, train_dataset, val_dataset):
    if train_dataset.num_attributes != val_dataset.num_attributes:
        raise ValueError(
            f"Train/val attribute counts differ: {train_dataset.num_attributes} vs {val_dataset.num_attributes}"
        )

    with path.open("w", encoding="utf-8") as file:
        json.dump(train_dataset.attribute_names, file, ensure_ascii=False, indent=2)


def train(args):
    data_dir = Path(args.data_dir)
    img_root_dir = Path(args.img_root)
    validate_paths(data_dir, img_root_dir)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_transform, val_transform = build_transforms()
    train_dataset = DeepFashionAttrDataset(data_dir / "train_parsed.json", img_root_dir, train_transform)
    val_dataset = DeepFashionAttrDataset(data_dir / "val_parsed.json", img_root_dir, val_transform)
    save_attribute_names(ATTRIBUTE_PATH, train_dataset, val_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")
    print(f"Attributes: {train_dataset.num_attributes}")

    model = build_model(train_dataset.num_attributes).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_dataset)
        val_metrics = evaluate(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss: {train_loss:.4f} | "
            f"val loss: {val_metrics['loss']:.4f} | "
            f"label acc: {val_metrics['label_accuracy']:.4f} | "
            f"exact match: {val_metrics['exact_match']:.4f}"
        )

        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  saved best model: {MODEL_PATH}")

    print(f"Training complete. Best val loss: {best_loss:.4f}")
    print(f"Attribute names: {ATTRIBUTE_PATH}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train a DeepFashion multi-label attribute CNN.")
    parser.add_argument("--data-dir", default=str(DATA_DIR), help="Folder containing train_parsed.json and val_parsed.json.")
    parser.add_argument("--img-root", default=str(IMG_ROOT_DIR), help="DeepFashion Img root directory.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def main():
    try:
        train(parse_args())
    except Exception as error:
        print(f"Attribute training failed: {error}")
        raise


if __name__ == "__main__":
    main()
