from pathlib import Path

from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best.pt"


class ClothesDetector:
    def __init__(self, model_path=DEFAULT_MODEL_PATH, conf=0.35):
        self.model_path = Path(model_path)
        self.conf = conf

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}\n"
                "Train on desktop, then copy best.pt to laptop/models/best.pt"
            )

        self.model = YOLO(str(self.model_path))

    def detect(self, frame):
        results = self.model(frame, conf=self.conf, verbose=False)
        detections = []

        if not results or results[0].boxes is None:
            return detections

        names = results[0].names
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            label = names.get(cls_id, str(cls_id))
            if label not in {"top", "bottom"}:
                continue

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int).tolist()
            detections.append(
                {
                    "label": label,
                    "confidence": float(box.conf[0]),
                    "bbox": (x1, y1, x2, y2),
                }
            )

        return detections
