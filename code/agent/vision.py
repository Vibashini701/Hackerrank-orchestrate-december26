import json
import time
from pathlib import Path
from typing import Any

from agent.llm_retry import generate_with_retry
from google import genai
from google.genai import types

DATASET_DIR = Path(__file__).resolve().parents[2] / "dataset"
CACHE_FILE = Path(__file__).resolve().parents[1] / "cache" / "media_cache.json"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".webm", ".mkv"}

MIME_MAP = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
}


def _load_cache() -> dict[str, Any]:
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_cache(cache: dict[str, Any]) -> None:
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def analyze_campaign_media(
    ads: list[dict[str, Any]],
    client: genai.Client,
    token_log: list[dict[str, Any]],
    model_name: str = "gemini-3.5-flash-lite",
) -> dict[str, str]:
    """Inspects and caches visual/video details for all media files attached to `ads`."""
    cache = _load_cache()
    results: dict[str, str] = {}
    dirty = False

    prompt = (
        "Analyze this ad creative carefully for a marketing audit. Report:\n"
        "1. Every piece of on-screen text, headline, offer, address, SKU/product name, and CTA button.\n"
        "2. Visual composition: what is shown in the top 75% vs bottom 25%, background objects, people, and whether it works without sound.\n"
        "3. If video: exact timestamp ranges (MM:SS-MM:SS) for every scene change, opening hook, product demo, UI walkthrough, or callout.\n"
        "Be concise, factual, and exact."
    )

    for ad in ads:
        ad_id = ad.get("ad_id", "unknown")
        raw_path = None
        for key in ("media_path", "asset_path", "file_path", "creative_path", "path"):
            if ad.get(key):
                raw_path = str(ad[key])
                break
        if not raw_path:
            continue

        candidate = DATASET_DIR / raw_path
        if not candidate.exists():
            candidate = DATASET_DIR / "media" / Path(raw_path).name
        if not candidate.exists():
            results[ad_id] = f"Media file missing at {raw_path}"
            continue

        cache_key = str(candidate.relative_to(DATASET_DIR)).replace("\\", "/")
        if cache_key in cache:
            results[ad_id] = cache[cache_key]
            continue

        ext = candidate.suffix.lower()
        mime_type = MIME_MAP.get(ext, "application/octet-stream")

        try:
            if ext in IMAGE_EXTS:
                data = candidate.read_bytes()
                resp, used_model = generate_with_retry(
                    client=client,
                    contents=[
                        types.Part.from_bytes(data=data, mime_type=mime_type),
                        prompt,
                    ],
                    primary_model=model_name,
                )
            elif ext in VIDEO_EXTS:
                uploaded = client.files.upload(file=str(candidate))
                while uploaded.state.name == "PROCESSING":
                    time.sleep(2)
                    uploaded = client.files.get(name=uploaded.name)
                resp, used_model = generate_with_retry(
                    client=client,
                    contents=[uploaded, prompt],
                    primary_model=model_name,
                )
            else:
                results[ad_id] = f"Unsupported media extension: {ext}"
                continue

            text = (resp.text or "").strip()
            usage = getattr(resp, "usage_metadata", None)
            token_log.append(
                {
                    "stage": "vision",
                    "model": used_model,
                    "asset": cache_key,
                    "input_tokens": getattr(usage, "prompt_token_count", 0) or 0,
                    "output_tokens": getattr(usage, "candidates_token_count", 0) or 0,
                }
            )
            cache[cache_key] = text
            results[ad_id] = text
            dirty = True
        except Exception as exc:
            results[ad_id] = f"Media inspection error ({cache_key}): {exc}"

    if dirty:
        _save_cache(cache)

    return results