import cv2
import numpy as np
from sklearn.cluster import KMeans


COLOR_NAMES = {
    "black": ((0, 0, 0), 70),
    "white": ((255, 255, 255), 65),
    "gray": ((128, 128, 128), 60),
    "red": ((220, 40, 40), 85),
    "orange": ((240, 140, 30), 85),
    "yellow": ((230, 210, 40), 85),
    "green": ((50, 160, 80), 90),
    "blue": ((50, 100, 220), 95),
    "navy": ((25, 45, 100), 80),
    "purple": ((130, 70, 170), 90),
    "pink": ((235, 120, 170), 85),
    "brown": ((120, 80, 45), 80),
    "beige": ((205, 180, 135), 75),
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


def extract_dominant_color(crop, clusters=3):
    if crop is None or crop.size == 0:
        return None

    crop = cv2.resize(crop, (120, 120), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    mask = (saturation > 25) & (value > 35)

    pixels = crop[mask]
    if len(pixels) < 50:
        pixels = crop.reshape(-1, 3)

    rgb_pixels = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2RGB).reshape(-1, 3)
    cluster_count = min(clusters, len(rgb_pixels))

    kmeans = KMeans(n_clusters=cluster_count, n_init=10, random_state=0)
    labels = kmeans.fit_predict(rgb_pixels)
    counts = np.bincount(labels)
    dominant_rgb = kmeans.cluster_centers_[counts.argmax()].astype(int)

    return {
        "rgb": tuple(int(value) for value in dominant_rgb),
        "name": nearest_color_name(dominant_rgb),
    }


def nearest_color_name(rgb):
    rgb = np.array(rgb)
    best_name = "unknown"
    best_distance = float("inf")

    for name, (target_rgb, weight) in COLOR_NAMES.items():
        target = np.array(target_rgb)
        distance = np.linalg.norm(rgb - target) / weight
        if distance < best_distance:
            best_name = name
            best_distance = distance

    return best_name
