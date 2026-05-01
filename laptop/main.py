import time
from collections import Counter, deque

import cv2

from color_extractor import crop_bbox, extract_dominant_color
from detector import ClothesDetector
from recommender import evaluate_outfit, load_outfits


def draw_detection(frame, detection, color_info):
    x1, y1, x2, y2 = detection["bbox"]
    label = detection["label"]
    confidence = detection["confidence"]
    color_name = color_info["name"] if color_info else "unknown"

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
    cv2.putText(
        frame,
        f"{label} {confidence:.2f} {color_name}",
        (x1, max(25, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 200, 255),
        2,
    )


def draw_status(frame, top_color, bottom_color, result):
    cv2.putText(
        frame,
        f"Top: {top_color or 'unknown'}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        frame,
        f"Bottom: {bottom_color or 'unknown'}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        frame,
        f"Score: {result['score']}",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        f"Style: {result['style']}",
        (20, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )


def print_recommendation(top_color, bottom_color, result):
    print("-" * 50)
    print("Top color:", top_color)
    print("Bottom color:", bottom_color)
    print("Score:", result["score"])
    print("Style:", result["style"])
    print("Feedback:", result["feedback"])
    print("Recommendation:", result["recommendation"])


def stable_color(history, new_color):
    if not new_color:
        return None

    history.append(new_color)
    return Counter(history).most_common(1)[0][0]


def main():
    detector = ClothesDetector()
    outfits = load_outfits()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    top_color_history = deque(maxlen=5)
    bottom_color_history = deque(maxlen=5)
    last_print_time = 0
    print_interval = 3
    result = {
        "score": 0,
        "style": "",
        "feedback": "",
        "recommendation": "",
    }

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        detections = detector.detect(frame)
        colors = {"top": None, "bottom": None}

        for detection in detections:
            crop = crop_bbox(frame, detection["bbox"])
            color_info = extract_dominant_color(crop)
            colors[detection["label"]] = color_info
            draw_detection(frame, detection, color_info)

        raw_top_name = colors["top"]["name"] if colors["top"] else None
        raw_bottom_name = colors["bottom"]["name"] if colors["bottom"] else None
        top_name = stable_color(top_color_history, raw_top_name)
        bottom_name = stable_color(bottom_color_history, raw_bottom_name)

        result = evaluate_outfit(top_name, bottom_name, outfits)
        draw_status(frame, top_name, bottom_name, result)

        current_time = time.time()
        if top_name and bottom_name and current_time - last_print_time >= print_interval:
            print_recommendation(top_name, bottom_name, result)
            last_print_time = current_time

        cv2.imshow("Fashion Coordinator", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
