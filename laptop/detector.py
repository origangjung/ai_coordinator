import os
from pathlib import Path

import cv2
from ultralytics import YOLO

from color_extractor import crop_bbox, extract_dominant_color


BASE_DIR = Path(__file__).resolve().parent
TRAINED_MODELS_DIR = Path(
    os.environ.get(
        "AI_PJ_TRAINED_MODELS_DIR",
        r"C:\Users\lgpc\OneDrive - 연암공과대학교산학협력단\바탕 화면\새 폴더 (2)",
    )
)
MODEL_PATH = TRAINED_MODELS_DIR / "fashion_yolo_best.pt"
LOCAL_MODEL_PATH = BASE_DIR / "models" / "best.pt"


class ClothesDetector:
    def __init__(self, model_path=MODEL_PATH, conf=0.35):
        self.model_path = self._resolve_model_path(model_path)
        self.conf = conf

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        self.model = YOLO(str(self.model_path))

    def detect(self, frame):
        results = self.model(frame, conf=self.conf, verbose=False)
        detections = []

        if not results or results[0].boxes is None:
            return detections

        names = results[0].names
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            label = names.get(cls_id, str(cls_id)).lower()

            if label not in {"top", "bottom"}:
                continue

            bbox = tuple(box.xyxy[0].cpu().numpy().astype(int).tolist())
            detections.append(
                {
                    "label": label,
                    "confidence": float(box.conf[0]),
                    "bbox": bbox,
                }
            )

        return detections

    @staticmethod
    def _resolve_model_path(model_path):
        model_path = Path(model_path)
        if model_path.exists():
            return model_path
        if model_path == MODEL_PATH and LOCAL_MODEL_PATH.exists():
            return LOCAL_MODEL_PATH
        return model_path


def main():
    model_path = ClothesDetector._resolve_model_path(MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = YOLO(str(model_path))
    cap = cv2.VideoCapture(0)

    print("Webcam started. Show your clothes. Press q to quit.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        results = model(frame, verbose=False)

        if results and results[0].boxes is not None:
            names = results[0].names

            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                label = names.get(cls_id, str(cls_id)).lower()

                if label not in {"top", "bottom"}:
                    continue

                bbox = tuple(box.xyxy[0].cpu().numpy().astype(int).tolist())
                crop_img = crop_bbox(frame, bbox)
                color_info = extract_dominant_color(crop_img)

                x1, y1, x2, y2 = bbox
                box_color = (0, 255, 0) if label == "top" else (255, 0, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

                if color_info is None:
                    info_text = f"{label}: color unknown"
                else:
                    info_text = (
                        f"{label}: {color_info['name']} "
                        f"{color_info['hex']} {color_info['confidence']:.0%}"
                    )
                    rgb = color_info["rgb"]
                    swatch_bgr = (rgb[2], rgb[1], rgb[0])
                    cv2.rectangle(frame, (x1, y1), (min(x1 + 28, x2), min(y1 + 28, y2)), swatch_bgr, -1)
                    cv2.rectangle(frame, (x1, y1), (min(x1 + 28, x2), min(y1 + 28, y2)), (255, 255, 255), 1)

                text_y = max(20, y1 - 10)
                cv2.putText(
                    frame,
                    info_text,
                    (x1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    box_color,
                    2,
                )

        cv2.imshow("Fashion AI - Color Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
