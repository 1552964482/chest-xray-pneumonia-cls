from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


class LLMClientError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMSettings:
    api_key: str
    base_url: str
    model: str


def load_dotenv(path: str | Path = ".env", override: bool = False) -> None:
    env_path = Path(path)
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and (override or key not in os.environ):
            os.environ[key] = value


def settings_from_env(env_path: str | Path = ".env") -> LLMSettings:
    # MIMO names intentionally take precedence, because this project uses an
    # OpenAI-compatible MIMO endpoint for all large-model calls.
    load_dotenv(env_path, override=False)
    api_key = os.getenv("MIMO_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("MIMO_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    model = os.getenv("MIMO_MODEL") or os.getenv("OPENAI_MODEL")

    missing = [
        name
        for name, value in {
            "MIMO_API_KEY or OPENAI_API_KEY": api_key,
            "MIMO_BASE_URL or OPENAI_BASE_URL": base_url,
            "MIMO_MODEL or OPENAI_MODEL": model,
        }.items()
        if not value
    ]
    if missing:
        raise LLMClientError(f"Missing LLM environment setting(s): {', '.join(missing)}")

    return LLMSettings(
        api_key=str(api_key),
        base_url=str(base_url).rstrip("/"),
        model=str(model),
    )


def image_data_url(path: str | Path) -> str:
    image_path = Path(path)
    mime_type = mimetypes.guess_type(image_path.name)[0] or "image/png"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def image_content_item(path: str | Path, detail: str = "low") -> Dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {
            "url": image_data_url(path),
            "detail": detail,
        },
    }


def parse_json_content(content: str) -> Any:
    text = content.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fall back to the first JSON-looking object/array. This keeps the scripts
    # usable with models that add a short natural-language preface.
    candidates = re.findall(r"(\{.*\}|\[.*\])", text, flags=re.DOTALL)
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    raise LLMClientError("LLM response did not contain valid JSON.")


class LLMClient:
    def __init__(self, settings: LLMSettings):
        self.settings = settings

    @classmethod
    def from_env(cls, env_path: str | Path = ".env") -> "LLMClient":
        return cls(settings_from_env(env_path))

    def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        timeout: int = 120,
        json_mode: bool = True,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        request = urllib.request.Request(
            url=f"{self.settings.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.settings.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise LLMClientError(f"LLM API HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise LLMClientError(f"LLM API request failed: {exc.reason}") from exc

    def chat_text(self, messages: List[Dict[str, Any]], **kwargs: Any) -> str:
        response = self.chat_completion(messages, **kwargs)
        try:
            return str(response["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMClientError("LLM API response did not match chat completion format.") from exc

    def chat_json(self, messages: List[Dict[str, Any]], **kwargs: Any) -> Any:
        return parse_json_content(self.chat_text(messages, **kwargs))
