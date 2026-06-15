import json
import os
from pathlib import Path

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
CACHE_PATH = PROJECT_ROOT / ".fashion_advice_cache.json"
DEFAULT_MODEL = "claude-sonnet-4-6"
DEFAULT_MAX_OUTPUT_TOKENS = 260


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


class FashionAdvisor:
    def __init__(self, model=None):
        load_env_file()
        self.model = model or os.getenv("OPENAI_FASHION_MODEL", DEFAULT_MODEL)
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
        self.max_output_tokens = int(os.getenv("OPENAI_FASHION_MAX_OUTPUT_TOKENS", DEFAULT_MAX_OUTPUT_TOKENS))
        self.use_cache = os.getenv("OPENAI_FASHION_CACHE", "1").lower() not in {"0", "false", "no"}
        self.disabled_reason = self._disabled_reason()
        self.enabled = self.disabled_reason is None
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url) if self.enabled else None
        self.cache = _load_cache() if self.use_cache else {}

    def advise(self, top_text, bottom_text, result):
        if not self.enabled:
            return None

        payload = {
            "detected_top": top_text,
            "detected_bottom": bottom_text,
            "local_score": result.get("score"),
            "local_style": result.get("style"),
            "local_feedback": result.get("feedback"),
            "local_recommendation": result.get("recommendation"),
        }
        cache_key = _cache_key(self.model, payload)
        if self.use_cache and cache_key in self.cache:
            return self.cache[cache_key]

        prompt = (
            "한국어 패션 스타일리스트처럼 답해. 입력된 상/하의와 기존 분석만 참고해서 "
            "현실적인 패션 페르소나와 짧은 추천을 만들어라. 과장 금지. "
            "JSON만 출력: "
            '{"persona":"15자 이내","summary":"한 문장",'
            '"feedback":"2문장 이내","recommendation":"1-2문장"}\n'
            f"입력:{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_output_tokens,
            )
            advice = _parse_advice(response.choices[0].message.content)
            if advice and self.use_cache:
                self.cache[cache_key] = advice
                _save_cache(self.cache)
            return advice
        except Exception as error:
            print(f"FashionAdvisor warning: GPT feedback failed ({error})")
            return None

    @staticmethod
    def _disabled_reason():
        if OpenAI is None:
            return "openai 패키지가 설치되어 있지 않습니다."

        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            return "OPENAI_API_KEY가 설정되어 있지 않습니다."
        if api_key.lower() in {"your_openai_api_key_here", "your_api_key_here"}:
            return "OPENAI_API_KEY가 예시 값으로 남아 있습니다."
        return None


def _load_cache(path=CACHE_PATH):
    path = Path(path)
    if not path.exists():
        return {}

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_cache(cache, path=CACHE_PATH):
    try:
        with Path(path).open("w", encoding="utf-8") as file:
            json.dump(cache, file, ensure_ascii=False, indent=2)
    except OSError as error:
        print(f"FashionAdvisor warning: cache save failed ({error})")


def _cache_key(model, payload):
    cache_payload = {
        "model": model,
        "top": payload.get("detected_top"),
        "bottom": payload.get("detected_bottom"),
        "score": payload.get("local_score"),
        "style": payload.get("local_style"),
    }
    return json.dumps(cache_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _parse_advice(text):
    if not text:
        return None

    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {
            "persona": "스타일 어드바이저",
            "summary": "",
            "feedback": text,
            "recommendation": "",
        }

    return {
        "persona": str(data.get("persona") or "스타일 어드바이저"),
        "summary": str(data.get("summary") or ""),
        "feedback": str(data.get("feedback") or ""),
        "recommendation": str(data.get("recommendation") or ""),
    }
