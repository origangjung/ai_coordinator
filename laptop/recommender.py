import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTFITS_PATH = BASE_DIR / "outfits.json"


def load_outfits(path=DEFAULT_OUTFITS_PATH):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        return data.get("outfits", [])
    return data


def evaluate_outfit(top_color, bottom_color, outfits=None):
    if not top_color or not bottom_color:
        return {
            "score": 0,
            "message": "Detect both top and bottom to evaluate outfit.",
            "feedback": "Stand fully in front of the camera.",
        }

    outfits = outfits if outfits is not None else load_outfits()
    top_name = top_color["name"]
    bottom_name = bottom_color["name"]

    for outfit in outfits:
        if outfit.get("top") == top_name and outfit.get("bottom") == bottom_name:
            return {
                "score": int(outfit.get("score", 80)),
                "message": outfit.get("message", "Good color match."),
                "feedback": outfit.get("feedback", "Keep this combination."),
            }

    neutral_colors = {"black", "white", "gray", "navy", "beige"}
    if top_name in neutral_colors or bottom_name in neutral_colors:
        return {
            "score": 75,
            "message": f"{top_name} top + {bottom_name} bottom is easy to style.",
            "feedback": "Neutral colors usually make the outfit stable.",
        }

    if top_name == bottom_name:
        return {
            "score": 70,
            "message": f"Monochrome {top_name} outfit detected.",
            "feedback": "Try adding contrast with shoes or accessories.",
        }

    return {
        "score": 60,
        "message": f"{top_name} top + {bottom_name} bottom detected.",
        "feedback": "Try matching one item with black, white, gray, navy, or beige.",
    }
