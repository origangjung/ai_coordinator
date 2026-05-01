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


def main():
    detector = ClothesDetector()
    outfits = load_outfits()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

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

        result = evaluate_outfit(colors["top"], colors["bottom"], outfits)
        cv2.putText(frame, f"Score: {result['score']}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 255, 80), 2)
        cv2.putText(frame, result["message"], (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(frame, result["feedback"], (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Fashion Coordinator", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
