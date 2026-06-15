import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTFITS_PATH = BASE_DIR / "outfits.json"

NEUTRAL_COLORS = {
    "black",
    "charcoal",
    "dark_gray",
    "gray",
    "light_gray",
    "white",
    "ivory",
    "cream",
    "navy",
    "beige",
}
SIMILAR_COLOR_GROUPS = [
    {"black", "charcoal", "dark_gray", "gray", "navy"},
    {"white", "ivory", "cream", "light_gray", "gray", "beige"},
    {"brown", "camel", "tan", "beige", "cream"},
    {"blue", "sky_blue", "cobalt", "navy"},
    {"green", "mint", "teal", "olive", "khaki", "beige", "brown"},
    {"red", "coral", "burgundy", "brown"},
    {"yellow", "mustard", "orange", "camel"},
    {"pink", "blush", "coral", "magenta"},
    {"purple", "lavender", "magenta", "burgundy"},
]
TOP_TYPES = {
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
}
BOTTOM_TYPES = {"Denim", "Pants", "Shorts", "Skirts"}
TYPE_COMPATIBILITY = {
    "Blazer": {"Denim", "Pants", "Skirts"},
    "Blouses_Shirts": {"Denim", "Pants", "Shorts", "Skirts"},
    "Cardigans": {"Denim", "Pants", "Skirts"},
    "Dresses": {"Pants"},
    "Graphic_Tees": {"Denim", "Pants", "Shorts", "Skirts"},
    "Jackets_Coats": {"Denim", "Pants", "Skirts"},
    "Jackets_Vests": {"Denim", "Pants", "Shorts", "Skirts"},
    "Shirts_Polos": {"Denim", "Pants", "Shorts", "Skirts"},
    "Sweaters": {"Denim", "Pants", "Skirts"},
    "Sweatshirts_Hoodies": {"Denim", "Pants", "Shorts"},
    "Tees_Tanks": {"Denim", "Pants", "Shorts", "Skirts"},
}
SIMILAR_TYPE_GROUPS = [
    {"Blazer", "Jackets_Coats", "Jackets_Vests"},
    {"Blouses_Shirts", "Shirts_Polos"},
    {"Graphic_Tees", "Tees_Tanks"},
    {"Cardigans", "Sweaters"},
    {"Denim", "Pants"},
]
COLOR_KO = {
    "black": "검정",
    "charcoal": "차콜",
    "dark_gray": "진회색",
    "white": "흰색",
    "ivory": "아이보리",
    "cream": "크림",
    "light_gray": "밝은 회색",
    "gray": "회색",
    "navy": "네이비",
    "beige": "베이지",
    "tan": "탄",
    "camel": "카멜",
    "brown": "갈색",
    "burgundy": "버건디",
    "blue": "파랑",
    "sky_blue": "하늘색",
    "cobalt": "코발트",
    "green": "초록",
    "mint": "민트",
    "teal": "틸",
    "olive": "올리브",
    "khaki": "카키",
    "red": "빨강",
    "yellow": "노랑",
    "mustard": "머스터드",
    "orange": "주황",
    "coral": "코랄",
    "peach": "피치",
    "purple": "보라",
    "lavender": "라벤더",
    "magenta": "마젠타",
    "pink": "분홍",
    "blush": "블러시",
}
TYPE_KO = {
    "Blazer": "블레이저",
    "Blouses_Shirts": "블라우스/셔츠",
    "Cardigans": "가디건",
    "Denim": "데님",
    "Dresses": "드레스",
    "Graphic_Tees": "그래픽 티셔츠",
    "Jackets_Coats": "재킷/코트",
    "Jackets_Vests": "재킷/베스트",
    "Pants": "팬츠",
    "Shirts_Polos": "셔츠/폴로",
    "Shorts": "반바지",
    "Skirts": "스커트",
    "Sweaters": "스웨터",
    "Sweatshirts_Hoodies": "스웨트셔츠/후디",
    "Tees_Tanks": "티셔츠/탱크톱",
    "top": "상의",
    "bottom": "하의",
}


def load_outfits(path=DEFAULT_OUTFITS_PATH):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []

    with path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    raw_outfits = data.get("outfits", []) if isinstance(data, dict) else data
    return [_normalize_outfit(outfit) for outfit in raw_outfits]


def evaluate_outfit(top_color, bottom_color, top_type=None, bottom_type=None, outfits=None):
    """Evaluate outfit by color only, or by color + clothing type when available."""
    if outfits is None and _looks_like_outfit_list(top_type):
        outfits = top_type
        top_type = None

    if not top_color or not bottom_color:
        return {
            "score": 0,
            "style": "unknown",
            "message": "상의와 하의를 모두 인식해야 코디를 평가할 수 있습니다.",
            "feedback": "상의와 하의가 모두 보이도록 카메라 앞에 서 주세요.",
            "recommendation": "카메라와의 거리를 조금 조정하고 전신이 보이게 해 보세요.",
            "best_match": None,
        }

    outfits = outfits if outfits is not None else load_outfits()
    outfits = [_normalize_outfit(outfit) for outfit in outfits]

    top_name = _color_name(top_color)
    bottom_name = _color_name(bottom_color)
    clean_top_type = _clean_type(top_type, TOP_TYPES)
    clean_bottom_type = _clean_type(bottom_type, BOTTOM_TYPES)
    use_type = bool(clean_top_type and clean_bottom_type)

    best_outfit = None
    best_rank = -1
    best_color_score = 0
    best_type_score = 0

    for outfit in outfits:
        color_score = _pair_color_score(
            top_name,
            bottom_name,
            outfit.get("top_color"),
            outfit.get("bottom_color"),
        )
        type_score = 100 if not use_type else _pair_type_score(
            clean_top_type,
            clean_bottom_type,
            outfit.get("top_type"),
            outfit.get("bottom_type"),
        )
        rank = color_score if not use_type else (color_score * 0.7) + (type_score * 0.3)

        if rank > best_rank:
            best_rank = rank
            best_outfit = outfit
            best_color_score = color_score
            best_type_score = type_score

    if best_outfit:
        base_score = int(best_outfit.get("score", 75))
        if use_type:
            final_score = round((base_score * (best_color_score / 100) * 0.7) + (best_type_score * 0.3))
        else:
            final_score = round(base_score * (0.65 + (best_color_score / 100) * 0.35))
        final_score = max(50, min(95, int(final_score)))
        is_exact_match = _is_exact_match(best_outfit, top_name, bottom_name, clean_top_type, clean_bottom_type)

        return {
            "score": final_score,
            "style": best_outfit.get("style", "casual"),
            "message": _summary_message(top_name, bottom_name, clean_top_type, clean_bottom_type),
            "feedback": _feedback_for_match(
                best_outfit,
                top_name,
                bottom_name,
                clean_top_type,
                clean_bottom_type,
                is_exact_match,
            ),
            "recommendation": _recommendation_for_match(
                best_outfit,
                top_name,
                bottom_name,
                clean_top_type,
                clean_bottom_type,
                is_exact_match,
            ),
            "best_match": best_outfit,
        }

    return _fallback_result(top_name, bottom_name, clean_top_type, clean_bottom_type)


def _normalize_outfit(outfit):
    normalized = dict(outfit)
    normalized.setdefault("top_color", normalized.get("top"))
    normalized.setdefault("bottom_color", normalized.get("bottom"))
    normalized.setdefault("top_type", normalized.get("top_type", "top"))
    normalized.setdefault("bottom_type", normalized.get("bottom_type", "bottom"))
    normalized.setdefault("style", normalized.get("style", "casual"))
    return normalized


def _looks_like_outfit_list(value):
    if not isinstance(value, list):
        return False
    return not value or isinstance(value[0], dict)


def _color_name(color):
    if isinstance(color, dict):
        return color.get("name", "unknown")
    return str(color or "unknown")


def _clean_type(value, allowed):
    if not value:
        return None
    value = str(value).strip()
    if value.lower() in {"unknown", "top", "bottom"}:
        return None
    for allowed_value in allowed:
        if value.lower() == allowed_value.lower():
            return allowed_value
    return None


def _single_color_score(detected, target):
    if detected == target:
        return 100
    if _is_similar_color(detected, target):
        return 78
    if detected in NEUTRAL_COLORS or target in NEUTRAL_COLORS:
        return 66
    return 38


def _pair_color_score(top_color, bottom_color, target_top_color, target_bottom_color):
    top_score = _single_color_score(top_color, target_top_color)
    bottom_score = _single_color_score(bottom_color, target_bottom_color)
    return (top_score + bottom_score) / 2


def _is_similar_color(left, right):
    if not left or not right:
        return False
    return any(left in group and right in group for group in SIMILAR_COLOR_GROUPS)


def _single_type_score(detected, target):
    if detected == target:
        return 100
    if _is_similar_type(detected, target):
        return 74
    return 42


def _is_similar_type(left, right):
    if not left or not right:
        return False
    return any(left in group and right in group for group in SIMILAR_TYPE_GROUPS)


def _pair_type_score(top_type, bottom_type, target_top_type, target_bottom_type):
    top_score = _single_type_score(top_type, target_top_type)
    bottom_score = _single_type_score(bottom_type, target_bottom_type)
    compatibility_bonus = 8 if bottom_type in TYPE_COMPATIBILITY.get(top_type, set()) else 0
    return min(100, ((top_score + bottom_score) / 2) + compatibility_bonus)


def _is_exact_match(outfit, top_color, bottom_color, top_type=None, bottom_type=None):
    if outfit.get("top_color") != top_color or outfit.get("bottom_color") != bottom_color:
        return False
    if top_type and outfit.get("top_type") != top_type:
        return False
    if bottom_type and outfit.get("bottom_type") != bottom_type:
        return False
    return True


def _ko_color(color):
    return COLOR_KO.get(str(color), str(color))


def _ko_type(clothing_type, fallback):
    return TYPE_KO.get(str(clothing_type or fallback), str(clothing_type or fallback))


def _item_text(color, clothing_type, fallback):
    return f"{_ko_color(color)} {_ko_type(clothing_type, fallback)}"


def _feedback_for_match(outfit, top_color, bottom_color, top_type, bottom_type, is_exact_match):
    top_text = _item_text(top_color, top_type, "top")
    bottom_text = _item_text(bottom_color, bottom_type, "bottom")

    if is_exact_match:
        return f"{top_text}와 {bottom_text} 조합은 현재 데이터 기준으로 잘 어울립니다."

    match_top = _item_text(outfit.get("top_color"), outfit.get("top_type"), "top")
    match_bottom = _item_text(outfit.get("bottom_color"), outfit.get("bottom_type"), "bottom")
    return (
        f"{top_text}와 {bottom_text} 조합입니다. "
        f"가장 가까운 추천 데이터는 {match_top}와 {match_bottom} 조합입니다."
    )


def _recommendation_for_match(outfit, top_color, bottom_color, top_type, bottom_type, is_exact_match):
    if is_exact_match:
        return "현재 조합을 유지해도 좋습니다. 신발이나 가방은 무채색 계열로 맞추면 안정적입니다."

    match_top = _item_text(outfit.get("top_color"), outfit.get("top_type"), "top")
    match_bottom = _item_text(outfit.get("bottom_color"), outfit.get("bottom_type"), "bottom")
    recommendation = f"더 안정적인 코디를 원하면 {match_top}와 {match_bottom} 조합을 참고해 보세요."
    if top_color == bottom_color:
        return f"전체가 {_ko_color(top_color)} 계열이라 단조로울 수 있습니다. 밝은 포인트를 하나 더하면 좋습니다. {recommendation}"
    return recommendation


def _summary_message(top_color, bottom_color, top_type=None, bottom_type=None):
    top_label = _item_text(top_color, top_type, "top")
    bottom_label = _item_text(bottom_color, bottom_type, "bottom")
    return f"{top_label} + {bottom_label}"


def _fallback_result(top_color, bottom_color, top_type=None, bottom_type=None):
    top_text = _item_text(top_color, top_type, "top")
    bottom_text = _item_text(bottom_color, bottom_type, "bottom")

    if top_color in NEUTRAL_COLORS or bottom_color in NEUTRAL_COLORS:
        score = 75
        feedback = f"{top_text}와 {bottom_text}는 무난하고 안정적인 조합입니다."
    elif top_color == bottom_color:
        score = 70
        feedback = f"{top_text}와 {bottom_text}는 톤이 비슷해 차분하지만 단조로울 수 있습니다."
    else:
        score = 60
        feedback = f"{top_text}와 {bottom_text}는 대비가 있어 조금 더 조화로운 색을 고려해 볼 수 있습니다."

    return {
        "score": score,
        "style": "casual",
        "message": _summary_message(top_color, bottom_color, top_type, bottom_type),
        "feedback": feedback,
        "recommendation": _fallback_recommendation(top_color, bottom_color),
        "best_match": None,
    }


def _fallback_recommendation(top_color, bottom_color):
    if top_color not in NEUTRAL_COLORS and bottom_color not in NEUTRAL_COLORS:
        return "검정, 흰색, 회색, 네이비, 베이지 중 하나를 더하면 전체가 더 안정적으로 보입니다."
    return "밝기 차이가 나는 신발이나 가방을 더하면 코디가 더 또렷해집니다."
