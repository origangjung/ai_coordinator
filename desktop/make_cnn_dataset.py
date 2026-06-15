from collections import Counter
from pathlib import Path

import cv2
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_ROOT = PROJECT_ROOT / "raw_datasets" / "clothing-detection"
OUTPUT_ROOT = Path(__file__).resolve().parent / "cnn_dataset"
TARGET_CLASSES = {"jacket", "shirt", "pants", "shorts", "skirt"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIN_CROP_SIZE = 20


def find_dataset_root(raw_root=DEFAULT_RAW_ROOT):
    raw_root = Path(raw_root)
    candidates = [raw_root, *raw_root.glob("*")]
    for candidate in candidates:
        if (candidate / "data.yaml").exists() and (candidate / "train").exists() and (candidate / "valid").exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find Roboflow dataset root under {raw_root}. "
        "Expected data.yaml, train/images, train/labels, valid/images, valid/labels."
    )


def load_class_map(data_yaml_path):
    with Path(data_yaml_path).open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    names = data.get("names")
    if isinstance(names, dict):
        return {int(class_id): name for class_id, name in names.items()}
    if isinstance(names, list):
        return {class_id: name for class_id, name in enumerate(names)}
    raise ValueError(f"Invalid names field in {data_yaml_path}")


def yolo_to_xyxy(label_values, image_width, image_height):
    class_id, x_center, y_center, width, height = label_values[:5]
    x_center *= image_width
    y_center *= image_height
    width *= image_width
    height *= image_height

    x1 = int(round(x_center - width / 2))
    y1 = int(round(y_center - height / 2))
    x2 = int(round(x_center + width / 2))
    y2 = int(round(y_center + height / 2))

    x1 = max(0, min(image_width - 1, x1))
    y1 = max(0, min(image_height - 1, y1))
    x2 = max(0, min(image_width, x2))
    y2 = max(0, min(image_height, y2))
    return x1, y1, x2, y2


def iter_images(images_dir):
    for image_path in sorted(Path(images_dir).iterdir()):
        if image_path.suffix.lower() in IMAGE_EXTENSIONS:
            yield image_path


def prepare_output_dirs(output_root=OUTPUT_ROOT):
    for split in ["train", "val"]:
        for class_name in sorted(TARGET_CLASSES):
            (output_root / split / class_name).mkdir(parents=True, exist_ok=True)


def crop_split(dataset_root, source_split, output_split, class_map, output_root=OUTPUT_ROOT):
    images_dir = dataset_root / source_split / "images"
    labels_dir = dataset_root / source_split / "labels"
    counts = Counter()
    skipped_small = 0
    skipped_missing_label = 0

    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(f"Missing images or labels directory for {source_split}: {dataset_root / source_split}")

    for image_path in iter_images(images_dir):
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            skipped_missing_label += 1
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Warning: failed to read image: {image_path}")
            continue

        image_height, image_width = image.shape[:2]
        saved_index = 0

        with label_path.open("r", encoding="utf-8") as file:
            for line in file:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue

                try:
                    values = [float(part) for part in parts[:5]]
                except ValueError:
                    continue

                class_id = int(values[0])
                class_name = class_map.get(class_id)
                if class_name not in TARGET_CLASSES:
                    continue

                x1, y1, x2, y2 = yolo_to_xyxy(values, image_width, image_height)
                crop_width = x2 - x1
                crop_height = y2 - y1
                if crop_width < MIN_CROP_SIZE or crop_height < MIN_CROP_SIZE:
                    skipped_small += 1
                    continue

                crop = image[y1:y2, x1:x2]
                output_name = f"{image_path.stem}_{saved_index}.jpg"
                output_path = output_root / output_split / class_name / output_name
                cv2.imwrite(str(output_path), crop)
                counts[class_name] += 1
                saved_index += 1

    return counts, skipped_small, skipped_missing_label


def main():
    dataset_root = find_dataset_root()
    class_map = load_class_map(dataset_root / "data.yaml")
    prepare_output_dirs()

    total_counts = Counter()
    split_map = {"train": "train", "valid": "val"}
    for source_split, output_split in split_map.items():
        counts, skipped_small, skipped_missing_label = crop_split(
            dataset_root,
            source_split,
            output_split,
            class_map,
        )
        total_counts.update(counts)
        print(f"\n[{output_split}] saved crops")
        for class_name in sorted(TARGET_CLASSES):
            print(f"  {class_name}: {counts[class_name]}")
        print(f"  skipped small crops: {skipped_small}")
        print(f"  images without labels: {skipped_missing_label}")

    print("\n[total] saved crops")
    for class_name in sorted(TARGET_CLASSES):
        print(f"  {class_name}: {total_counts[class_name]}")
    print(f"\nOutput: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
