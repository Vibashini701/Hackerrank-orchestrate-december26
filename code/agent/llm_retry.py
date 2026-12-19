import random
import time
from typing import Any

FALLBACK_MODELS = [
    "gemini-2.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-pro",
]

EXHAUSTED_DAILY_MODELS: set[str] = {"gemini-3.6-flash"}


def generate_with_retry(
    client: Any,
    contents: Any,
    config: Any = None,
    primary_model: str | None = None,
    max_retries: int = 12,
) -> tuple[Any, str]:
    """Calls Gemini with model rotation and skips models whose daily quota is exhausted."""
    models = [m for m in FALLBACK_MODELS if m not in EXHAUSTED_DAILY_MODELS]
    if not models:
        models = list(FALLBACK_MODELS)

    if primary_model and primary_model in models:
        models.remove(primary_model)
        models.insert(0, primary_model)

    last_err: Exception | None = None
    for attempt in range(max_retries):
        available = [m for m in models if m not in EXHAUSTED_DAILY_MODELS] or models
        chosen_model = available[attempt % len(available)]
        try:
            kwargs: dict[str, Any] = {
                "model": chosen_model,
                "contents": contents,
            }
            if config is not None:
                kwargs["config"] = config
            resp = client.models.generate_content(**kwargs)
            return resp, chosen_model
        except Exception as e:
            last_err = e
            err_str = str(e)
            if "PerDay" in err_str or "limit: 20" in err_str:
                EXHAUSTED_DAILY_MODELS.add(chosen_model)
                print(f"[QUOTA] {chosen_model} hit daily cap; skipping for rest of run.")
                continue
            if any(
                code in err_str
                for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "500")
            ):
                sleep_s = min(8.0, (1.35 ** attempt) + random.uniform(0.2, 0.7))
                time.sleep(sleep_s)
            elif "404" in err_str or "NOT_FOUND" in err_str:
                EXHAUSTED_DAILY_MODELS.add(chosen_model)
                continue
            else:
                raise
    assert last_err is not None
    raise last_err