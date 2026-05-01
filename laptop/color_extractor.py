import cv2
import numpy as np
from sklearn.cluster import KMeans


COLOR_PALETTE = {
    "black": (18, 18, 18),
    "white": (238, 238, 232),
    "gray": (128, 128, 128),
    "red": (205, 40, 45),
    "orange": (230, 115, 35),
    "yellow": (225, 205, 45),
    "green": (45, 145, 75),
    "blue": (45, 95, 205),
    "navy": (25, 45, 105),
    "purple": (125, 65, 165),
    "pink": (225, 110, 165),
    "brown": (115, 70, 40),
    "beige": (205, 180, 135),
}


def crop_bbox(frame, bbox):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(width - 1, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(0, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def center_crop(crop, margin_ratio=0.10):
    height, width = crop.shape[:2]
    x_margin = int(width * margin_ratio)
    y_margin = int(height * margin_ratio)
    return crop[y_margin : height - y_margin, x_margin : width - x_margin]


def center_ellipse_mask(height, width):
    y_grid, x_grid = np.ogrid[:height, :width]
    x_center = (width - 1) / 2
    y_center = (height - 1) / 2
    x_radius = width * 0.46
    y_radius = height * 0.46
    return ((x_grid - x_center) / x_radius) ** 2 + ((y_grid - y_center) / y_radius) ** 2 <= 1


def rgb_to_lab(rgb):
    rgb_pixel = np.uint8([[rgb]])
    return cv2.cvtColor(rgb_pixel, cv2.COLOR_RGB2LAB)[0][0].astype(float)


def extract_dominant_color(crop, clusters=6):
    if crop is None or crop.size == 0:
        return None

    crop = center_crop(crop)
    if crop.size == 0:
        return None

    crop = cv2.resize(crop, (180, 180), interpolation=cv2.INTER_AREA)
    crop = cv2.bilateralFilter(crop, 7, 45, 45)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    center_mask = center_ellipse_mask(*value.shape)

    dark_ratio = np.mean(value < 55)
    light_gray_ratio = np.mean((saturation < 35) & (value > 170))
    low_value = np.percentile(value[center_mask], 8)
    high_value = np.percentile(value[center_mask], 94)

    if dark_ratio > 0.35:
        mask = center_mask & (value < 105)
    elif light_gray_ratio > 0.35:
        mask = center_mask & (saturation < 55) & (value > 125)
    else:
        mask = center_mask & (saturation > 28) & (value >= low_value) & (value <= high_value)

    pixels = crop[mask]
    if len(pixels) < 120:
        pixels = crop[center_mask]

    lab_pixels = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    cluster_count = min(clusters, len(lab_pixels))

    kmeans = KMeans(n_clusters=cluster_count, n_init=10, random_state=0)
    labels = kmeans.fit_predict(lab_pixels)
    counts = np.bincount(labels)

    best_label = choose_best_cluster(pixels, labels, counts)
    dominant_bgr = np.median(pixels[labels == best_label], axis=0).astype(np.uint8)
    dominant_rgb = cv2.cvtColor(dominant_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2RGB)[0][0]
    color_name = nearest_color_name(dominant_rgb)
    confidence = float(counts[best_label] / counts.sum())
    rgb_tuple = tuple(int(value) for value in dominant_rgb)

    return {
        "rgb": rgb_tuple,
        "hex": "#{:02X}{:02X}{:02X}".format(*rgb_tuple),
        "name": color_name,
        "confidence": round(confidence, 2),
    }


def choose_best_cluster(bgr_pixels, labels, counts):
    total = counts.sum()
    best_label = int(counts.argmax())
    best_score = -1

    for label, count in enumerate(counts):
        cluster = bgr_pixels[labels == label]
        hsv = cv2.cvtColor(cluster.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        median_saturation = np.median(hsv[:, 1])
        median_value = np.median(hsv[:, 2])

        score = count / total
        score *= 1.0 + min(median_saturation / 255, 1) * 0.25

        if median_value < 25 or median_value > 245:
            score *= 0.75

        if score > best_score:
            best_score = score
            best_label = label

    return best_label


def nearest_color_name(rgb):
    rgb_pixel = np.uint8([[rgb]])
    hue, saturation, value = cv2.cvtColor(rgb_pixel, cv2.COLOR_RGB2HSV)[0][0]

    if value < 50:
        return "black"
    if saturation < 32:
        if value > 205:
            return "white"
        return "gray"

    if 8 <= hue < 22 and value < 165:
        return "brown"
    if 16 <= hue < 32 and saturation < 105 and value > 135:
        return "beige"

    rgb_lab = rgb_to_lab(rgb)
    best_name = "unknown"
    best_distance = float("inf")

    for name, target_rgb in COLOR_PALETTE.items():
        if name in {"black", "white", "gray"}:
            continue

        target_lab = rgb_to_lab(target_rgb)
        distance = np.linalg.norm(rgb_lab - target_lab)
        if distance < best_distance:
            best_name = name
            best_distance = distance

    return best_name
