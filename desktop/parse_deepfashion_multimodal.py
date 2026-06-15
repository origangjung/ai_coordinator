import argparse
import json
import random
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE_ROOT = Path(r"C:\Users\user\Downloads\DeepFashion")
DEFAULT_OUTPUT_DIR = BASE_DIR / "deepfashion_data"
DEFAULT_VAL_RATIO = 0.1
DEFAULT_SEED = 42

LABEL_FILES = {
    "shape": ("labels/labels/shape/shape_anno_all.txt", 12),
    "fabric": ("labels/labels/texture/fabric_ann.txt", 3),
    "pattern": ("labels/labels/texture/pattern_ann.txt", 3),
}


def read_label_file(path, expected_columns):
    labels = {}
    value_sets = [set() for _ in range(expected_columns)]

    with Path(path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != expected_columns + 1:
                raise ValueError(
                    f"Invalid column count in {path} line {line_number}: "
                    f"expected {expected_columns + 1}, got {len(parts)}"
                )

            image_name = parts[0]
            values = [int(value) for value in parts[1:]]
            labels[image_name] = values
            for index, value in enumerate(values):
                value_sets[index].add(value)

    return labels, [sorted(values) for values in value_sets]


def build_attribute_names(label_value_sets):
    names = []
    offsets = {}
    cursor = 0

    for group_name, value_sets in label_value_sets.items():
        offsets[group_name] = []
        for column_index, values in enumerate(value_sets):
            value_to_index = {}
            for value in values:
                attr_name = f"{group_name}_{column_index:02d}_value_{value}"
                value_to_index[value] = cursor
                names.append(attr_name)
                cursor += 1
            offsets[group_name].append(value_to_index)

    return names, offsets


def encode_attributes(image_name, grouped_labels, offsets, num_attributes):
    vector = [0.0] * num_attributes

    for group_name, labels in grouped_labels.items():
        values = labels[image_name]
        for column_index, value in enumerate(values):
            attr_index = offsets[group_name][column_index][value]
            vector[attr_index] = 1.0

    return vector


def build_samples(source_root):
    source_root = Path(source_root)
    images_dir = source_root / "images" / "images"
    if not images_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {images_dir}")

    grouped_labels = {}
    label_value_sets = {}
    for group_name, (relative_path, expected_columns) in LABEL_FILES.items():
        label_path = source_root / relative_path
        if not label_path.exists():
            raise FileNotFoundError(f"Label file not found: {label_path}")

        labels, value_sets = read_label_file(label_path, expected_columns)
        grouped_labels[group_name] = labels
        label_value_sets[group_name] = value_sets

    image_names = set(grouped_labels["shape"])
    for labels in grouped_labels.values():
        image_names &= set(labels)

    existing_images = {path.name for path in images_dir.iterdir() if path.is_file()}
    image_names &= existing_images
    image_names = sorted(image_names)

    attribute_names, offsets = build_attribute_names(label_value_sets)
    samples = [
        {
            "path": image_name,
            "attributes": encode_attributes(image_name, grouped_labels, offsets, len(attribute_names)),
        }
        for image_name in image_names
    ]

    return samples, attribute_names, images_dir


def write_split(samples, attribute_names, output_dir, val_ratio, seed):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)

    val_count = max(1, int(len(shuffled) * val_ratio))
    val_samples = shuffled[:val_count]
    train_samples = shuffled[val_count:]

    payloads = {
        "train_parsed.json": train_samples,
        "val_parsed.json": val_samples,
    }

    for file_name, split_samples in payloads.items():
        payload = {
            "attribute_names": attribute_names,
            "samples": split_samples,
        }
        with (output_dir / file_name).open("w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False)

    return len(train_samples), len(val_samples)


def parse_args():
    parser = argparse.ArgumentParser(description="Convert DeepFashion-MultiModal labels into attribute JSON files.")
    parser.add_argument("--source-root", default=str(DEFAULT_SOURCE_ROOT), help="DeepFashion-MultiModal root folder.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output folder for parsed JSON files.")
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    samples, attribute_names, images_dir = build_samples(args.source_root)
    train_count, val_count = write_split(samples, attribute_names, args.output_dir, args.val_ratio, args.seed)

    print(f"Images root: {images_dir}")
    print(f"Attributes: {len(attribute_names)}")
    print(f"Train samples: {train_count}")
    print(f"Val samples: {val_count}")
    print(f"Output: {Path(args.output_dir)}")


if __name__ == "__main__":
    main()
