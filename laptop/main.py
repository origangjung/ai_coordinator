from collections import Counter, defaultdict, deque

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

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
MIN_TYPE_CONFIDENCE = 0.55
HOODIE_MIN_CONFIDENCE = 0.82
MIN_FINAL_OBSERVATIONS = 8
HISTORY_SIZE = 15
RESULT_WINDOW_NAME = "Fashion Coordinator"
KOREAN_FONT_PATH = "C:/Windows/Fonts/malgun.ttf"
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


def draw_detection(frame, detection, color_info, type_info=None):
    x1, y1, x2, y2 = detection["bbox"]
    label = detection["label"]
    confidence = detection["confidence"]
    color_name = color_info["name"] if color_info else "unknown"
    type_name = type_info["label"] if type_info and type_info["label"] != "unknown" else label

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
    cv2.putText(
        frame,
        f"{label} {confidence:.2f} {color_name} {type_name}",
        (x1, max(25, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 200, 255),
        2,
    )


def _label_text(color_info, type_name, fallback_part):
    color_name = color_info["name"] if color_info else "unknown"
    clean_type = type_name if type_name not in {None, "unknown"} else fallback_part
    return f"{color_name} {clean_type}"


def _stable_value(history, new_value):
    if not new_value:
        return None

    history.append(new_value)
    return Counter(history).most_common(1)[0][0]


def _stable_color_info(history, color_info):
    if not color_info:
        return None

    stable_name = _stable_value(history, color_info.get("name"))
    if not stable_name:
        return color_info

    stable_info = dict(color_info)
    stable_info["name"] = stable_name
    return stable_info


def _select_best_detections(detections):
    selected = {}
    for detection in detections:
        part = detection["label"]
        if part not in {"top", "bottom"}:
            continue
        if part not in selected or detection["confidence"] > selected[part]["confidence"]:
            selected[part] = detection
    return selected.values()


def _type_label_for_part(part, type_info):
    if not type_info or type_info["label"] == "unknown":
        return None
    if type_info["confidence"] < MIN_TYPE_CONFIDENCE:
        return None
    label = TYPE_ALIASES.get(str(type_info["label"]).strip().lower(), type_info["label"])
    if label == "Sweatshirts_Hoodies" and type_info["confidence"] < HOODIE_MIN_CONFIDENCE:
        return "Tees_Tanks"
    if label not in ALLOWED_TYPES.get(part, set()):
        return None
    return label


def _stable_type(history, part, type_info):
    type_label = _type_label_for_part(part, type_info)
    if not type_label:
        return part
    return _stable_value(history, type_label) or part


def _most_common(values, fallback=None):
    values = [value for value in values if value]
    if not values:
        return fallback
    return Counter(values).most_common(1)[0][0]


def _weighted_most_common(items, fallback=None):
    scores = defaultdict(float)
    for name, weight in items:
        if not name:
            continue
        scores[name] += max(float(weight or 0.0), 0.05)
    if not scores:
        return fallback
    return max(scores.items(), key=lambda item: item[1])[0]


def _final_color_info(observations, part):
    color_name = _weighted_most_common(
        (
            (item.get(f"{part}_color"), item.get(f"{part}_color_confidence", 0.5))
            for item in observations
        )
    )
    if not color_name:
        return None
    return {"name": color_name}


def _final_type(observations, part):
    return _most_common((item.get(f"{part}_type") for item in observations), part)


def _build_final_result(observations, outfits):
    if len(observations) < MIN_FINAL_OBSERVATIONS:
        return {
            "ready": False,
            "title": "최종 분석",
            "message": "인식된 프레임이 부족합니다.",
            "feedback": "전신이 보이게 서서 조금 더 촬영해 주세요.",
            "recommendation": "상의와 하의가 모두 보이면 분석이 더 정확해집니다.",
        }

    top_color = _final_color_info(observations, "top")
    bottom_color = _final_color_info(observations, "bottom")
    top_type = _final_type(observations, "top")
    bottom_type = _final_type(observations, "bottom")
    result = evaluate_outfit(
        top_color,
        bottom_color,
        top_type=top_type,
        bottom_type=bottom_type,
        outfits=outfits,
    )
    top_text = _label_text(top_color, top_type, "top")
    bottom_text = _label_text(bottom_color, bottom_type, "bottom")

    return {
        "ready": True,
        "title": "최종 분석",
        "top": top_text,
        "bottom": bottom_text,
        "score": result["score"],
        "style": result.get("style", "casual"),
        "message": result.get("message", ""),
        "feedback": result.get("feedback", ""),
        "recommendation": result.get("recommendation", ""),
    }


def _apply_ai_advice(final_result, advisor):
    if not final_result["ready"]:
        return final_result

    if not advisor.enabled:
        final_result["persona"] = "기본 코디 분석"
        final_result["ai_summary"] = f"GPT 피드백 비활성화: {advisor.disabled_reason}"
        return final_result

    base_result = {
        "score": final_result["score"],
        "style": final_result["style"],
        "feedback": final_result["feedback"],
        "recommendation": final_result["recommendation"],
    }
    advice = advisor.advise(final_result["top"], final_result["bottom"], base_result)
    if not advice:
        final_result["persona"] = "기본 코디 분석"
        return final_result

    final_result["persona"] = advice.get("persona") or "스타일 어드바이저"
    final_result["ai_summary"] = advice.get("summary", "")
    final_result["feedback"] = advice.get("feedback") or final_result["feedback"]
    final_result["recommendation"] = advice.get("recommendation") or final_result["recommendation"]
    return final_result


def _print_final_result(final_result):
    print("\n" + "=" * 40)
    print(final_result["title"])
    if not final_result["ready"]:
        print(final_result["message"])
        print(final_result["feedback"])
        print(final_result["recommendation"])
        return

    print(f"상의: {final_result['top']}")
    print(f"하의: {final_result['bottom']}")
    print(f"코디 점수: {final_result['score']}")
    print(f"스타일: {final_result['style']}")
    print(f"페르소나: {final_result.get('persona', '기본 코디 분석')}")
    if final_result.get("ai_summary"):
        print(f"요약: {final_result['ai_summary']}")
    print(f"평가: {final_result['feedback']}")
    print(f"추천: {final_result['recommendation']}")


def _load_font(size):
    try:
        return ImageFont.truetype(KOREAN_FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def _wrap_text(text, font, max_width):
    if not text:
        return []

    lines = []
    current = ""
    for word in str(text).split():
        candidate = word if not current else f"{current} {word}"
        if font.getlength(candidate) <= max_width:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = word
    if current:
        lines.append(current)
    return lines


def _draw_wrapped_text(draw, text, xy, font, fill, max_width, line_gap=8):
    x, y = xy
    for line in _wrap_text(text, font, max_width):
        draw.text((x, y), line, font=font, fill=fill)
        y += font.size + line_gap
    return y


def _make_result_frame(final_result, width=900, height=760):
    image = Image.new("RGB", (width, height), (24, 28, 34))
    draw = ImageDraw.Draw(image)
    title_font = _load_font(42)
    score_font = _load_font(72)
    label_font = _load_font(26)
    body_font = _load_font(24)
    small_font = _load_font(20)

    accent = (85, 220, 165)
    text = (244, 247, 250)
    muted = (184, 194, 204)
    panel = (34, 40, 48)

    draw.rounded_rectangle((36, 34, width - 36, height - 34), radius=18, fill=panel)
    draw.text((70, 62), final_result["title"], font=title_font, fill=text)

    if not final_result["ready"]:
        y = 150
        y = _draw_wrapped_text(draw, final_result["message"], (70, y), label_font, accent, width - 140)
        y = _draw_wrapped_text(draw, final_result["feedback"], (70, y + 16), body_font, text, width - 140)
        _draw_wrapped_text(draw, final_result["recommendation"], (70, y + 16), body_font, muted, width - 140)
        draw.text((70, height - 82), "q 또는 아무 키를 누르면 종료됩니다.", font=small_font, fill=muted)
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    draw.text((70, 145), str(final_result["score"]), font=score_font, fill=accent)
    draw.text((190, 178), "점", font=label_font, fill=accent)
    draw.text((70, 245), f"상의: {final_result['top']}", font=label_font, fill=text)
    draw.text((70, 285), f"하의: {final_result['bottom']}", font=label_font, fill=text)
    draw.text((70, 325), f"스타일: {final_result['style']}", font=label_font, fill=muted)

    persona = final_result.get("persona", "기본 코디 분석")
    draw.text((70, 365), f"페르소나: {persona}", font=label_font, fill=accent)

    y = 420
    if final_result.get("ai_summary"):
        y = _draw_wrapped_text(draw, final_result["ai_summary"], (70, y), body_font, text, width - 140)
        y += 14
    draw.text((70, y), "평가", font=label_font, fill=accent)
    y = _draw_wrapped_text(draw, final_result["feedback"], (70, y + 42), body_font, text, width - 140)
    draw.text((70, y + 24), "추천", font=label_font, fill=accent)
    _draw_wrapped_text(draw, final_result["recommendation"], (70, y + 66), body_font, text, width - 140)

    draw.text((70, height - 82), "q 또는 아무 키를 누르면 종료됩니다.", font=small_font, fill=muted)
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def _show_final_result(final_result):
    result_frame = _make_result_frame(final_result)
    while True:
        cv2.imshow(RESULT_WINDOW_NAME, result_frame)
        key = cv2.waitKey(0) & 0xFF
        if key != 255:
            break
    cv2.destroyWindow(RESULT_WINDOW_NAME)


def main():
    detector = ClothesDetector()
    classifier = ClothesClassifier()
    advisor = FashionAdvisor()
    outfits = load_outfits()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    final_observations = []
    color_history = {
        "top": deque(maxlen=HISTORY_SIZE),
        "bottom": deque(maxlen=HISTORY_SIZE),
    }
    type_history = {
        "top": deque(maxlen=HISTORY_SIZE),
        "bottom": deque(maxlen=HISTORY_SIZE),
    }

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        detections = detector.detect(frame)
        colors = {"top": None, "bottom": None}
        types = {"top": "top", "bottom": "bottom"}

        for detection in _select_best_detections(detections):
            part = detection["label"]
            crop = crop_bbox(frame, detection["bbox"])
            color_info = extract_dominant_color(crop, part=part)
            type_info = classifier.predict(crop)

            colors[part] = _stable_color_info(color_history[part], color_info)
            types[part] = _stable_type(type_history[part], part, type_info)
            draw_detection(frame, detection, colors[part], {"label": types[part], "confidence": type_info["confidence"]})

        result = evaluate_outfit(
            colors["top"],
            colors["bottom"],
            top_type=types["top"],
            bottom_type=types["bottom"],
            outfits=outfits,
        )

        top_text = _label_text(colors["top"], types["top"], "top")
        bottom_text = _label_text(colors["bottom"], types["bottom"], "bottom")
        if colors["top"] and colors["bottom"]:
            final_observations.append(
                {
                    "top_color": colors["top"]["name"],
                    "top_color_confidence": colors["top"].get("confidence", 0.5),
                    "bottom_color": colors["bottom"]["name"],
                    "bottom_color_confidence": colors["bottom"].get("confidence", 0.5),
                    "top_type": types["top"],
                    "bottom_type": types["bottom"],
                }
            )

        cv2.putText(frame, f"Top: {top_text}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 255, 80), 2)
        cv2.putText(frame, f"Bottom: {bottom_text}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 255, 80), 2)
        cv2.putText(frame, f"Score: {result['score']}", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 255, 80), 2)

        cv2.imshow("Fashion Coordinator", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    final_result = _build_final_result(final_observations, outfits)
    final_result = _apply_ai_advice(final_result, advisor)
    _print_final_result(final_result)
    _show_final_result(final_result)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
