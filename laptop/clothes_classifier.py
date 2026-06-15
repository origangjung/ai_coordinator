import json
import os
from pathlib import Path

import cv2
from PIL import Image

try:
    import torch
    from torchvision import models, transforms
except ImportError:
    torch = None
    models = None
    transforms = None


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
ENV_PATH = PROJECT_ROOT / ".env"
TRAINED_MODELS_DIR = Path(
    os.environ.get(
        "AI_PJ_TRAINED_MODELS_DIR",
        r"C:\Users\lgpc\OneDrive - 연암공과대학교산학협력단\바탕 화면\새 폴더 (2)",
    )
)
DEFAULT_MODEL_PATH = TRAINED_MODELS_DIR / "clothes_cnn.pt"
DEFAULT_CLASS_PATH = TRAINED_MODELS_DIR / "class_names.json"
LOCAL_MODEL_PATH = BASE_DIR / "models" / "clothes_cnn.pt"
LOCAL_CLASS_PATH = BASE_DIR / "models" / "class_names.json"
IMAGE_SIZE = 224


class ClothesClassifier:
    def __init__(self, model_path=DEFAULT_MODEL_PATH, class_path=DEFAULT_CLASS_PATH):
        load_env_file()
        if model_path == DEFAULT_MODEL_PATH:
            model_path = Path(os.environ.get("AI_PJ_TRAINED_MODELS_DIR", TRAINED_MODELS_DIR)) / "clothes_cnn.pt"
        if class_path == DEFAULT_CLASS_PATH:
            class_path = Path(os.environ.get("AI_PJ_TRAINED_MODELS_DIR", TRAINED_MODELS_DIR)) / "class_names.json"
        self.model_path, self.class_path = self._resolve_paths(model_path, class_path)
        self.device = torch.device("cuda" if torch and torch.cuda.is_available() else "cpu") if torch else None
        self.class_names = []
        self.model = None
        self.transform = self._build_transform()
        self._load()

    def predict(self, crop_img, top_k=None):
        if self.model is None or crop_img is None:
            return {"label": "unknown", "confidence": 0.0, "candidates": []}

        try:
            image = self._to_pil(crop_img)
            tensor = self.transform(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(tensor)
                probabilities = torch.softmax(outputs, dim=1)[0]
                confidence, index = torch.max(probabilities, dim=0)
                top_count = min(top_k or len(self.class_names), len(self.class_names), probabilities.numel())
                top_confidences, top_indices = torch.topk(probabilities, k=top_count)

            label = self.class_names[int(index)] if int(index) < len(self.class_names) else "unknown"
            candidates = [
                {
                    "label": self.class_names[int(candidate_index)]
                    if int(candidate_index) < len(self.class_names)
                    else "unknown",
                    "confidence": float(candidate_confidence),
                }
                for candidate_confidence, candidate_index in zip(top_confidences, top_indices)
            ]
            return {"label": label, "confidence": float(confidence), "candidates": candidates}
        except Exception as error:
            print(f"ClothesClassifier warning: prediction failed ({error})")
            return {"label": "unknown", "confidence": 0.0, "candidates": []}

    def _load(self):
        if torch is None or models is None or transforms is None:
            print(
                "ClothesClassifier: torch/torchvision not installed. "
                "Using color-only outfit evaluation."
            )
            return

        if not self.model_path.exists() or not self.class_path.exists():
            print(
                "ClothesClassifier: CNN model not found. "
                "Using color-only outfit evaluation."
            )
            return

        try:
            with self.class_path.open("r", encoding="utf-8") as file:
                self.class_names = json.load(file)

            self.model = models.mobilenet_v3_small(weights=None)
            in_features = self.model.classifier[-1].in_features
            self.model.classifier[-1] = torch.nn.Linear(in_features, len(self.class_names))
            try:
                state_dict = torch.load(self.model_path, map_location=self.device, weights_only=True)
            except TypeError:
                state_dict = torch.load(self.model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()
        except Exception as error:
            print(f"ClothesClassifier warning: failed to load CNN model ({error})")
            self.model = None
            self.class_names = []

    @staticmethod
    def _resolve_paths(model_path, class_path):
        model_path = Path(model_path)
        class_path = Path(class_path)
        if model_path.exists() and class_path.exists():
            return model_path, class_path
        if model_path == DEFAULT_MODEL_PATH and class_path == DEFAULT_CLASS_PATH:
            if LOCAL_MODEL_PATH.exists() and LOCAL_CLASS_PATH.exists():
                return LOCAL_MODEL_PATH, LOCAL_CLASS_PATH
        return model_path, class_path

    @staticmethod
    def _build_transform():
        if transforms is None:
            return None
        return transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    @staticmethod
    def _to_pil(crop_img):
        if isinstance(crop_img, Image.Image):
            return crop_img.convert("RGB")

        if hasattr(crop_img, "shape"):
            rgb = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)
            return Image.fromarray(rgb)

        raise TypeError("crop_img must be an OpenCV image or PIL image")


def load_env_file(path=ENV_PATH):
    path = Path(path)
    if not path.exists():
        return

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))
