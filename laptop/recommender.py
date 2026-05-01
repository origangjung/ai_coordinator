import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTFITS_PATH = BASE_DIR / "outfits.json"

COLOR_FAMILIES = {
    "black": ["black", "dark"],
    "white": ["white", "ivory"],
    "gray": ["gray", "grey", "silver"],
    "blue": ["blue", "navy", "skyblue"],
    "navy": ["navy", "blue"],
    "red": ["red", "wine", "burgundy"],
    "green": ["green", "khaki", "olive"],
    "beige": ["beige", "brown", "cream"],
    "brown": ["brown", "beige"],
    "yellow": ["yellow", "cream", "beige"],
    "orange": ["orange", "brown"],
    "purple": ["purple", "wine", "burgundy"],
    "pink": ["pink", "red"],
}


def load_outfits(path=DEFAULT_OUTFITS_PATH):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        return data.get("outfits", [])
    return data


def normalize_color(color):
    if not color:
        return None

    if isinstance(color, dict):
        color = color.get("name")

    return str(color).strip().lower()


def is_similar_color(color1, color2):
    color1 = normalize_color(color1)
    color2 = normalize_color(color2)

    if not color1 or not color2:
        return False

    if color1 == color2:
        return True

    family1 = COLOR_FAMILIES.get(color1, [color1])
    family2 = COLOR_FAMILIES.get(color2, [color2])

    return bool(set(family1) & set(family2))


def calculate_similarity(top_color, bottom_color, outfit):
    score = 0
    outfit_top = normalize_color(outfit.get("top_color"))
    outfit_bottom = normalize_color(outfit.get("bottom_color"))

    if top_color == outfit_top:
        score += 50
    elif is_similar_color(top_color, outfit_top):
        score += 35

    if bottom_color == outfit_bottom:
        score += 50
    elif is_similar_color(bottom_color, outfit_bottom):
        score += 35

    return score


def evaluate_outfit(top_color, bottom_color, outfits=None):
    top_name = normalize_color(top_color)
    bottom_name = normalize_color(bottom_color)

    if not top_name or not bottom_name:
        return {
            "score": 0,
            "style": "unknown",
            "message": "Detect both top and bottom to evaluate outfit.",
            "feedback": "상의와 하의를 모두 인식해야 코디를 평가할 수 있습니다.",
            "recommendation": "카메라 앞에 전신이 잘 보이도록 서 주세요.",
            "best_match": None,
        }

    outfits = outfits if outfits is not None else load_outfits()

    best_match = None
    best_similarity = -1

    for outfit in outfits:
        similarity = calculate_similarity(top_name, bottom_name, outfit)

        if similarity > best_similarity:
            best_similarity = similarity
            best_match = outfit

    if best_match is None:
        return {
            "score": 50,
            "style": "unknown",
            "message": f"{top_name} top + {bottom_name} bottom detected.",
            "feedback": "아직 비교할 코디 데이터가 부족합니다.",
            "recommendation": "outfits.json에 더 많은 코디 조합을 추가해 주세요.",
            "best_match": None,
        }

    base_score = int(best_match.get("score", 75))
    match_top = normalize_color(best_match.get("top_color"))
    match_bottom = normalize_color(best_match.get("bottom_color"))

    if best_similarity >= 100:
        final_score = base_score
        feedback = best_match.get("feedback", "좋은 색상 조합입니다.")
        recommendation = best_match.get("recommendation", "현재 조합을 유지해도 좋습니다.")

    elif best_similarity >= 70:
        final_score = max(70, base_score - 8)
        feedback = (
            f"{top_name} 상의와 {bottom_name} 하의 조합은 꽤 무난합니다. "
            f"비슷한 좋은 조합으로는 {match_top} 상의와 {match_bottom} 하의가 있습니다."
        )
        recommendation = best_match.get("recommendation", "비슷한 계열의 색을 유지하면 좋습니다.")

    elif best_similarity >= 50:
        final_score = max(60, base_score - 18)
        feedback = (
            f"{top_name} 상의와 {bottom_name} 하의 조합은 나쁘지 않지만 "
            "조금 더 어울리는 색 조합을 고려할 수 있습니다."
        )
        recommendation = (
            f"{match_top} 상의와 {match_bottom} 하의 조합을 추천합니다. "
            f"{best_match.get('recommendation', '')}"
        )

    else:
        final_score = 50
        feedback = (
            f"{top_name} 상의와 {bottom_name} 하의 조합은 현재 데이터 기준으로 "
            "유사한 좋은 코디가 적어 개선이 필요할 수 있습니다."
        )
        recommendation = (
            f"추천 조합은 {match_top} 상의와 {match_bottom} 하의입니다. "
            f"{best_match.get('recommendation', '')}"
        )

    return {
        "score": final_score,
        "style": best_match.get("style", "unknown"),
        "message": f"{top_name} top + {bottom_name} bottom detected.",
        "feedback": feedback,
        "recommendation": recommendation,
        "best_match": {
            "top_color": match_top,
            "bottom_color": match_bottom,
        },
    }


if __name__ == "__main__":
    result = evaluate_outfit("black", "black")

    print("점수:", result["score"])
    print("스타일:", result["style"])
    print("평가:", result["feedback"])
    print("추천:", result["recommendation"])
    print("가장 유사한 코디:", result["best_match"])
