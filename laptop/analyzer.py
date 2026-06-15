from collections import Counter, defaultdict
from functools import lru_cache

import cv2
import numpy as np

from clothes_classifier import ClothesClassifier
from color_extractor import crop_bbox, extract_dominant_color
from detector import ClothesDetector
from fashion_advisor import FashionAdvisor
from recommender import evaluate_outfit, load_outfits


ALLOWED_TYPES = {
    "top": {
        "Blazer",
        "Blouses_Shirts",
        "Cardigans",
        "Dresses",
        "Graphic_Tees",
        "Jackets_Coats",
        "Jackets_Vests",
        "Shirts_Polos",
        "Sweaters",
        "Sweatshirts_Hoodies",
        "Tees_Tanks",
    },
    "bottom": {"Denim", "Pants", "Shorts", "Skirts"},
}
TYPE_ALIASES = {
    "jacket": "Jackets_Coats",
    "coat": "Jackets_Coats",
    "blazer": "Blazer",
    "shirt": "Tees_Tanks",
    "t-shirt": "Tees_Tanks",
    "tee": "Tees_Tanks",
    "tees_tanks": "Tees_Tanks",
    "top": "Tees_Tanks",
    "hoodie": "Sweatshirts_Hoodies",
    "sweatshirt": "Sweatshirts_Hoodies",
    "sweatshirts_hoodies": "Sweatshirts_Hoodies",
    "pants": "Pants",
    "denim": "Denim",
    "shorts": "Shorts",
    "skirt": "Skirts",
    "skirts": "Skirts",
}
MIN_TYPE_CONFIDENCE = 0.55
MIN_PART_CANDIDATE_CONFIDENCE = 0.16
MIN_BOTTOM_CANDIDATE_CONFIDENCE = 0.045
HOODIE_MIN_CONFIDENCE = 0.22
HOODIE_CLOSE_MARGIN = 0.22
TOP_LIGHTWEIGHT_TYPES = {
    "Blouses_Shirts",
    "Graphic_Tees",
    "Shirts_Polos",
    "Tees_Tanks",
}
TOP_HEAVY_TYPES = {
    "Blazer",
    "Cardigans",
    "Jackets_Coats",
    "Jackets_Vests",
    "Sweaters",
}
TOP_HEAVY_MIN_CONFIDENCE = 0.72
TOP_HEAVY_CLOSE_MARGIN = 0.18
TOP_HEAVY_LOW_CONFIDENCE_WEIGHT = 0.55


@lru_cache(maxsize=1)
def _detector():
    return ClothesDetector()


@lru_cache(maxsize=1)
def _models():
    return {
        "detector": _detector(),
        "classifier": ClothesClassifier(),
        "advisor": FashionAdvisor(),
        "outfits": load_outfits(),
    }


def check_alignment_image_bytes(image_blob):
    frame = _decode_image(image_blob)
    if frame is None:
        return {"ready": False, "top": False, "bottom": False}

    parts = {detection["label"] for detection in _detector().detect(frame)}
    return {
        "ready": "top" in parts and "bottom" in parts,
        "top": "top" in parts,
        "bottom": "bottom" in parts,
    }


def analyze_image_bytes(image_blobs):
    models = _models()
    observations = []

    for image_blob in image_blobs:
        frame = _decode_image(image_blob)
        if frame is None:
            continue

        observation = _analyze_frame(
            frame,
            models["detector"],
            models["classifier"],
        )
        if observation:
            observations.append(observation)

    result = _build_result(observations, models["outfits"])
    return _apply_ai_advice(result, models["advisor"])


def _decode_image(image_blob):
    image_array = np.frombuffer(image_blob, dtype=np.uint8)
    if image_array.size == 0:
        return None
    return cv2.imdecode(image_array, cv2.IMREAD_COLOR)


def _analyze_frame(frame, detector, classifier):
    detections = _select_best_detections(detector.detect(frame))
    observation = {}

    for detection in detections:
        part = detection["label"]
        crop = crop_bbox(frame, detection["bbox"])
        color_info = extract_dominant_color(crop, part=part)
        type_info = classifier.predict(crop)
        type_label, type_confidence = _type_label_for_part(part, type_info, detection)
        type_label = type_label or part

        if color_info:
            observation[f"{part}_color"] = color_info["name"]
            observation[f"{part}_color_hex"] = color_info["hex"]
            observation[f"{part}_color_rgb"] = color_info["rgb"]
            observation[f"{part}_color_confidence"] = color_info.get("confidence", 0.5)
        observation[f"{part}_type"] = type_label
        observation[f"{part}_type_confidence"] = type_confidence
        observation[f"{part}_type_candidates"] = type_info.get("candidates", [])
        observation[f"{part}_confidence"] = detection.get("confidence", 0.0)

    return observation if observation else None


def _select_best_detections(detections):
    selected = {}
    for detection in detections:
        part = detection["label"]
        if part not in {"top", "bottom"}:
            continue
        if part not in selected or detection["confidence"] > selected[part]["confidence"]:
            selected[part] = detection
    return selected.values()


def _type_label_for_part(part, type_info, detection=None):
    if not type_info or type_info["label"] == "unknown":
        return None, 0.0

    candidates = _normalized_type_candidates(type_info)
    part_candidates = [
        candidate
        for candidate in candidates
        if candidate["label"] in ALLOWED_TYPES.get(part, set())
    ]
    if not part_candidates:
        return None, 0.0

    best = max(part_candidates, key=lambda item: item["confidence"])

    if part == "top":
        best = _refine_top_type_candidate(best, part_candidates)
        hoodie = _find_candidate(part_candidates, "Sweatshirts_Hoodies")
        if hoodie and hoodie["confidence"] >= HOODIE_MIN_CONFIDENCE:
            if best["label"] in {"Jackets_Coats", "Jackets_Vests", "Tees_Tanks", "Sweaters"}:
                if hoodie["confidence"] >= best["confidence"] - HOODIE_CLOSE_MARGIN:
                    return hoodie["label"], hoodie["confidence"]

    min_confidence = MIN_TYPE_CONFIDENCE
    if best["confidence"] < min_confidence:
        if part == "bottom" and best["confidence"] >= MIN_BOTTOM_CANDIDATE_CONFIDENCE:
            return best["label"], best["confidence"]
        if best["confidence"] >= MIN_PART_CANDIDATE_CONFIDENCE:
            return best["label"], best["confidence"]
        if part == "bottom":
            return _infer_bottom_type_from_bbox(detection), max(best["confidence"], 0.08)
        return None, best["confidence"]

    return best["label"], best["confidence"]


def _refine_top_type_candidate(best, candidates):
    if best["label"] not in TOP_HEAVY_TYPES:
        return best

    lightweight = [
        candidate
        for candidate in candidates
        if candidate["label"] in TOP_LIGHTWEIGHT_TYPES
    ]
    if not lightweight:
        if best["confidence"] < TOP_HEAVY_MIN_CONFIDENCE:
            return {"label": "Tees_Tanks", "confidence": max(best["confidence"], 0.10)}
        return best

    light_best = max(lightweight, key=lambda item: item["confidence"])
    heavy_is_weak = best["confidence"] < TOP_HEAVY_MIN_CONFIDENCE
    light_is_close = light_best["confidence"] >= best["confidence"] - TOP_HEAVY_CLOSE_MARGIN
    if heavy_is_weak or light_is_close:
        return light_best

    return best


def _infer_bottom_type_from_bbox(detection):
    if not detection:
        return "Pants"

    x1, y1, x2, y2 = detection["bbox"]
    width = max(x2 - x1, 1)
    height = max(y2 - y1, 1)
    aspect = height / width
    if aspect >= 0.85:
        return "Pants"
    return "Skirts"


def _normalized_type_candidates(type_info):
    raw_candidates = type_info.get("candidates") or [
        {"label": type_info.get("label"), "confidence": type_info.get("confidence", 0.0)}
    ]
    normalized = []
    merged = defaultdict(float)

    for candidate in raw_candidates:
        label = TYPE_ALIASES.get(
            str(candidate.get("label", "")).strip().lower(),
            candidate.get("label"),
        )
        if not label:
            continue
        merged[label] += float(candidate.get("confidence", 0.0) or 0.0)

    for label, confidence in merged.items():
        normalized.append({"label": label, "confidence": confidence})
    return normalized


def _find_candidate(candidates, label):
    for candidate in candidates:
        if candidate["label"] == label:
            return candidate
    return None


def _build_result(observations, outfits):
    top_color = _final_color_info(observations, "top")
    bottom_color = _final_color_info(observations, "bottom")
    top_type = _final_type(observations, "top")
    bottom_type = _final_type(observations, "bottom")

    if not top_color or not bottom_color:
        return {
            "ready": False,
            "message": "상의와 하의를 모두 인식하지 못했습니다.",
            "feedback": "카메라에 상의와 하의가 함께 보이도록 한 번 더 촬영해 주세요.",
            "recommendation": "몸 전체가 화면 중앙에 오도록 한 발 정도 뒤로 물러서면 인식률이 좋아집니다.",
            "observations": len(observations),
        }

    result = evaluate_outfit(
        top_color,
        bottom_color,
        top_type=top_type,
        bottom_type=bottom_type,
        outfits=outfits,
    )
    final_result = {
        "ready": True,
        "top": _item_payload(top_color, top_type, "top"),
        "bottom": _item_payload(bottom_color, bottom_type, "bottom"),
        "score": result["score"],
        "style": result.get("style", "casual"),
        "message": result.get("message", ""),
        "feedback": result.get("feedback", ""),
        "recommendation": result.get("recommendation", ""),
        "observations": len(observations),
    }
    return final_result


def _final_color_info(observations, part):
    color_name = _weighted_most_common(
        (
            (item.get(f"{part}_color"), item.get(f"{part}_color_confidence", 0.5))
            for item in observations
        )
    )
    if not color_name:
        return None

    color_hex = _most_common(
        (
            item.get(f"{part}_color_hex")
            for item in observations
            if item.get(f"{part}_color") == color_name
        )
    )
    color_rgb = _most_common_tuple(
        (
            item.get(f"{part}_color_rgb")
            for item in observations
            if item.get(f"{part}_color") == color_name
        )
    )
    return {"name": color_name, "hex": color_hex, "rgb": color_rgb}


def _final_type(observations, part):
    fallback = part
    scores = defaultdict(float)
    for item in observations:
        label = item.get(f"{part}_type")
        if not label or label == part:
            continue
        confidence = item.get(f"{part}_type_confidence", 0.0)
        weight = max(float(confidence or 0.0), 0.08)
        if part == "top" and label in TOP_HEAVY_TYPES and weight < TOP_HEAVY_MIN_CONFIDENCE:
            weight *= TOP_HEAVY_LOW_CONFIDENCE_WEIGHT
        scores[label] += weight

    if not scores:
        return fallback
    return max(scores.items(), key=lambda item: item[1])[0]


def _weighted_most_common(items, fallback=None):
    scores = defaultdict(float)
    for name, weight in items:
        if not name:
            continue
        scores[name] += max(float(weight or 0.0), 0.05)
    if not scores:
        return fallback
    return max(scores.items(), key=lambda item: item[1])[0]


def _most_common(values, fallback=None):
    values = [value for value in values if value]
    if not values:
        return fallback
    return Counter(values).most_common(1)[0][0]


def _most_common_tuple(values, fallback=None):
    normalized = [tuple(value) for value in values if value]
    if not normalized:
        return fallback
    return list(Counter(normalized).most_common(1)[0][0])


def _item_payload(color_info, clothing_type, fallback):
    color_name = color_info.get("name") if color_info else "unknown"
    return {
        "color": color_name,
        "hex": color_info.get("hex") if color_info else None,
        "type": clothing_type or fallback,
        "label": f"{color_name} {clothing_type or fallback}",
    }


def _apply_ai_advice(final_result, advisor):
    if not final_result["ready"]:
        return final_result

    if not advisor.enabled:
        final_result["persona"] = "기본 코디 분석"
        return final_result

    advice = advisor.advise(
        final_result["top"]["label"],
        final_result["bottom"]["label"],
        {
            "score": final_result["score"],
            "style": final_result["style"],
            "feedback": final_result["feedback"],
            "recommendation": final_result["recommendation"],
        },
    )
    if not advice:
        final_result["persona"] = "기본 코디 분석"
        return final_result

    final_result["persona"] = advice.get("persona") or "AI 스타일 어드바이저"
    final_result["ai_summary"] = advice.get("summary", "")
    final_result["feedback"] = advice.get("feedback") or final_result["feedback"]
    final_result["recommendation"] = advice.get("recommendation") or final_result["recommendation"]
    return final_result
