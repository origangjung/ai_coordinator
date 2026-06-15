import json
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "cnn_dataset"
MODEL_DIR = BASE_DIR / "cnn_models"
MODEL_PATH = MODEL_DIR / "clothes_cnn.pt"
CLASS_PATH = MODEL_DIR / "class_names.json"
CLASS_NAMES = ["jacket", "shirt", "pants", "shorts", "skirt"]
EPOCHS = 10
BATCH_SIZE = 32
IMAGE_SIZE = 224


class FixedOrderImageFolder(datasets.ImageFolder):
    def find_classes(self, directory):
        classes = [class_name for class_name in CLASS_NAMES if (Path(directory) / class_name).is_dir()]
        if classes != CLASS_NAMES:
            missing = sorted(set(CLASS_NAMES) - set(classes))
            raise FileNotFoundError(f"Missing class folders in {directory}: {missing}")
        class_to_idx = {class_name: index for index, class_name in enumerate(classes)}
        return classes, class_to_idx


def validate_dataset(dataset_root=DATASET_ROOT):
    train_dir = dataset_root / "train"
    val_dir = dataset_root / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"cnn_dataset not found at {dataset_root}. "
            "Run desktop/make_cnn_dataset.py before training."
        )

    empty_classes = []
    for split_dir in [train_dir, val_dir]:
        for class_name in CLASS_NAMES:
            class_dir = split_dir / class_name
            image_count = sum(1 for path in class_dir.glob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if image_count == 0:
                empty_classes.append(str(class_dir))

    if empty_classes:
        raise ValueError(
            "Some CNN dataset folders are empty. Check the crop generation result:\n"
            + "\n".join(f"  - {path}" for path in empty_classes)
        )


def build_datasets():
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

    train_dataset = FixedOrderImageFolder(DATASET_ROOT / "train", transform=train_transform)
    val_dataset = FixedOrderImageFolder(DATASET_ROOT / "val", transform=val_transform)
    return train_dataset, val_dataset


def build_model(num_classes):
    try:
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)
    except Exception as error:
        print(f"Warning: pretrained weights could not be loaded ({error}). Training from scratch.")
        model = models.mobilenet_v3_small(weights=None)

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    return correct / total if total else 0.0


def train():
    validate_dataset()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_dataset, val_dataset = build_datasets()
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = build_model(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)

    best_accuracy = 0.0
    for epoch in range(1, EPOCHS + 1):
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
        val_accuracy = evaluate(model, val_loader, device)
        print(f"Epoch {epoch:02d}/{EPOCHS} | train loss: {train_loss:.4f} | val accuracy: {val_accuracy:.4f}")

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(model.state_dict(), MODEL_PATH)
            with CLASS_PATH.open("w", encoding="utf-8") as file:
                json.dump(CLASS_NAMES, file, ensure_ascii=False, indent=2)
            print(f"  saved best model: {MODEL_PATH}")

    print(f"Training complete. Best accuracy: {best_accuracy:.4f}")
    print(f"Class names: {CLASS_PATH}")


def main():
    try:
        train()
    except Exception as error:
        print(f"Training failed: {error}")
        raise


if __name__ == "__main__":
    main()
