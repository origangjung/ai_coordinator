import cv2
import numpy as np
from sklearn.cluster import KMeans


COLOR_PALETTE = {
    "black": (18, 18, 18),
    "charcoal": (48, 51, 52),
    "dark_gray": (82, 82, 82),
    "white": (238, 238, 232),
    "ivory": (244, 238, 218),
    "cream": (236, 222, 185),
    "light_gray": (190, 190, 186),
    "gray": (128, 128, 128),
    "burgundy": (105, 24, 38),
    "red": (205, 40, 45),
    "coral": (225, 95, 82),
    "orange": (230, 115, 35),
    "peach": (230, 160, 128),
    "yellow": (225, 205, 45),
    "mustard": (188, 142, 32),
    "olive": (95, 112, 54),
    "khaki": (146, 134, 88),
    "green": (45, 145, 75),
    "mint": (125, 205, 170),
    "teal": (28, 125, 132),
    "sky_blue": (112, 170, 220),
    "blue": (45, 95, 205),
    "cobalt": (30, 70, 180),
    "navy": (25, 45, 105),
    "lavender": (170, 145, 210),
    "purple": (125, 65, 165),
    "magenta": (190, 55, 150),
    "pink": (225, 110, 165),
    "blush": (230, 175, 185),
    "tan": (180, 135, 92),
    "camel": (166, 112, 58),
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


def clothing_sample_mask(height, width, part=None):
    base_mask = center_ellipse_mask(height, width)
    y_grid, x_grid = np.ogrid[:height, :width]
    x_inner = (x_grid >= width * 0.20) & (x_grid <= width * 0.80)

    if part == "top":
        # Avoid neckline, arms, and background; favor the torso fabric.
        y_inner = (y_grid >= height * 0.28) & (y_grid <= height * 0.86)
    elif part == "bottom":
        # Avoid waistband, shoes, and floor; favor thigh/shorts fabric.
        y_inner = (y_grid >= height * 0.18) & (y_grid <= height * 0.82)
    else:
        y_inner = (y_grid >= height * 0.12) & (y_grid <= height * 0.88)

    return base_mask & x_inner & y_inner


def likely_skin_mask(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]

    hsv_skin = (hue <= 24) & (saturation >= 22) & (saturation <= 145) & (value >= 65)
    ycrcb_skin = (cr >= 133) & (cr <= 178) & (cb >= 77) & (cb <= 135)
    return hsv_skin & ycrcb_skin


def rgb_to_lab(rgb):
    rgb_pixel = np.uint8([[rgb]])
    return cv2.cvtColor(rgb_pixel, cv2.COLOR_RGB2LAB)[0][0].astype(float)


def _color_result(name, rgb, confidence):
    rgb_tuple = tuple(int(value) for value in rgb)
    return {
        "rgb": rgb_tuple,
        "hex": "#{:02X}{:02X}{:02X}".format(*rgb_tuple),
        "name": name,
        "confidence": round(float(confidence), 2),
    }


def _white_override(crop, hsv, center_mask):
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    center_count = np.count_nonzero(center_mask)
    if center_count == 0:
        return None

    neutral_bright = center_mask & (value >= 150) & (saturation <= 58)
    warm_or_shadow_white = (
        center_mask
        & (value >= 172)
        & (saturation <= 82)
        & ~((8 <= hue) & (hue <= 28) & (saturation > 52))
    )
    white_mask = neutral_bright | warm_or_shadow_white
    white_ratio = np.count_nonzero(white_mask) / center_count

    # Only let white bypass clustering when it is genuinely the main fabric,
    # not a print/logo on a darker or more colorful garment.
    dark_ratio = np.count_nonzero(center_mask & (value < 85)) / center_count
    colorful_ratio = np.count_nonzero(center_mask & (saturation > 70) & (value > 70)) / center_count
    if white_ratio < 0.52 or dark_ratio > 0.24 or colorful_ratio > white_ratio:
        return None

    white_hsv = hsv[white_mask]
    median_saturation = float(np.median(white_hsv[:, 1]))
    median_value = float(np.median(white_hsv[:, 2]))
    if median_value < 215 or median_saturation > 78:
        return None

    overall_saturation = float(np.median(saturation[center_mask]))
    overall_value = float(np.median(value[center_mask]))
    if overall_value < 210:
        return None
    if overall_saturation <= 45 and overall_value >= 145 and white_ratio >= 0.32:
        median_value = max(median_value, overall_value)

    white_bgr = np.median(crop[white_mask], axis=0).astype(np.uint8)
    white_rgb = cv2.cvtColor(white_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2RGB)[0][0]
    return _color_result("white", white_rgb, min(0.98, max(0.55, white_ratio)))


def extract_dominant_color(crop, clusters=6, part=None):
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
    center_mask = clothing_sample_mask(*value.shape, part=part)
    fallback_mask = center_ellipse_mask(*value.shape)

    white_result = _white_override(crop, hsv, center_mask)
    if white_result is not None:
        return white_result

    sample_mask = center_mask
    if part == "bottom":
        non_skin_mask = sample_mask & ~likely_skin_mask(crop)
        if np.count_nonzero(non_skin_mask) >= 160:
            sample_mask = non_skin_mask

    pixels = crop[sample_mask]
    if len(pixels) < 120:
        pixels = crop[fallback_mask]

    lab_pixels = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    cluster_count = min(clusters, len(lab_pixels))

    kmeans = KMeans(n_clusters=cluster_count, n_init=10, random_state=0)
    labels = kmeans.fit_predict(lab_pixels)
    counts = np.bincount(labels)

    color_name, dominant_bgr, confidence = dominant_named_color(pixels, labels, counts)
    dominant_rgb = cv2.cvtColor(dominant_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2RGB)[0][0]
    return _color_result(color_name, dominant_rgb, confidence)


def dominant_named_color(bgr_pixels, labels, counts):
    color_scores = {}
    color_labels = {}

    for label, count in enumerate(counts):
        cluster = bgr_pixels[labels == label]
        if len(cluster) == 0:
            continue

        dominant_bgr = np.median(cluster, axis=0).astype(np.uint8)
        dominant_rgb = cv2.cvtColor(dominant_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2RGB)[0][0]
        color_name = nearest_color_name(dominant_rgb)
        color_scores[color_name] = color_scores.get(color_name, 0) + int(count)
        color_labels.setdefault(color_name, []).append(label)

    if not color_scores:
        best_label = choose_best_cluster(bgr_pixels, labels, counts)
        dominant_bgr = np.median(bgr_pixels[labels == best_label], axis=0).astype(np.uint8)
        dominant_rgb = cv2.cvtColor(dominant_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2RGB)[0][0]
        return nearest_color_name(dominant_rgb), dominant_bgr, float(counts[best_label] / counts.sum())

    color_name = max(color_scores.items(), key=lambda item: item[1])[0]
    selected_labels = color_labels[color_name]
    selected_pixels = bgr_pixels[np.isin(labels, selected_labels)]
    dominant_bgr = np.median(selected_pixels, axis=0).astype(np.uint8)
    confidence = color_scores[color_name] / counts.sum()
    return color_name, dominant_bgr, float(confidence)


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
        score *= 1.0 + min(median_saturation / 255, 1) * 0.08

        if median_value < 25:
            score *= 0.9

        if score > best_score:
            best_score = score
            best_label = label

    return best_label


def nearest_color_name(rgb):
    rgb_pixel = np.uint8([[rgb]])
    hue, saturation, value = cv2.cvtColor(rgb_pixel, cv2.COLOR_RGB2HSV)[0][0]

    if value < 58:
        return "black"
    if saturation < 34:
        if 12 <= hue <= 38 and saturation >= 8 and value > 235:
            return "ivory"
        if 12 <= hue <= 38 and saturation >= 12 and value > 168:
            return "cream"
        if value > 228:
            return "white"
        if value > 156:
            return "light_gray"
        if value < 86:
            return "black"
        if value < 112:
            return "charcoal"
        return "gray"
    if saturation < 58 and value > 156:
        if 14 <= hue <= 35:
            return "ivory" if value > 235 else "cream"
        return "light_gray"

    if saturation >= 42:
        if hue <= 5 or hue >= 172:
            return "burgundy" if value < 120 else "red"
        if hue <= 13:
            return "brown" if value < 145 else "orange"
        if hue <= 16:
            return "camel" if saturation < 125 else "orange"
        if hue <= 35:
            return "mustard" if value < 210 else "yellow"
        if hue <= 48:
            return "khaki" if saturation < 95 else "olive"
        if hue <= 78:
            if saturation < 95 and value > 145:
                return "mint"
            return "olive" if value < 120 else "green"
        if hue <= 95:
            return "teal"
        if hue <= 125:
            if value <= 112:
                return "navy"
            if saturation < 135 and value > 145:
                return "sky_blue"
            return "cobalt" if saturation > 135 else "blue"
        if hue <= 150:
            return "lavender" if saturation < 95 and value > 145 else "purple"
        if hue <= 169:
            if saturation < 85 and value > 145:
                return "blush"
            return "magenta" if saturation > 115 else "pink"

    rgb_lab = rgb_to_lab(rgb)
    best_name = "unknown"
    best_distance = float("inf")

    for name, target_rgb in COLOR_PALETTE.items():
        target_lab = rgb_to_lab(target_rgb)
        distance = np.linalg.norm(rgb_lab - target_lab)
        if distance < best_distance:
            best_name = name
            best_distance = distance

    return best_name
