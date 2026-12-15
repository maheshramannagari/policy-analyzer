"""Local Ollama HTTP client for PolicyMind AI (100% Free & Offline).

Optimised for Windows 11 machines with 8 GB RAM:
- Defaults to `qwen2.5:1.5b` (lightweight ~1 GB quantized model) with bounded context
  window (`num_ctx=2048`) and short `keep_alive` (`5m`) so RAM is released cleanly.
- Strictly confines outbound requests to loopback (`127.0.0.1` / `localhost`) to
  prevent SSRF and guarantee zero cloud or paid API transmission.
- Never fabricates AI answers when Ollama or the configured model is unavailable.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

import httpx

from backend.config.settings import settings

ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class OllamaEngineError(RuntimeError):
    """Typed error raised when the local Ollama runtime cannot serve an answer."""

    def __init__(self, code: str, message: str, remediation: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.remediation = remediation


def validate_local_ollama_url(raw_url: str | None = None) -> str:
    """Validate that Ollama base URL points strictly to local loopback."""
    url = (raw_url or settings.OLLAMA_BASE_URL or "http://127.0.0.1:11434").strip().rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise OllamaEngineError(
            code="OLLAMA_INVALID_URL",
            message="Ollama base URL must use http:// on localhost.",
            remediation="Set OLLAMA_BASE_URL=http://127.0.0.1:11434 in .env.",
        )
    hostname = (parsed.hostname or "").lower()
    if hostname not in ALLOWED_LOCAL_HOSTS:
        raise OllamaEngineError(
            code="OLLAMA_NON_LOCAL_BLOCKED",
            message="PolicyMind AI restricts LLM inference to local Ollama (127.0.0.1 / localhost) only.",
            remediation="Set OLLAMA_BASE_URL=http://127.0.0.1:11434 in .env.",
        )
    return url


def _model_matches(requested: str, installed_names: list[str]) -> bool:
    req = requested.strip().lower()
    if not req:
        return False
    for name in installed_names:
        cand = name.strip().lower()
        if cand == req:
            return True
        # Handle implicit ':latest' tags in Ollama
        if ":" not in req and cand == f"{req}:latest":
            return True
    return False


def check_ollama_health(
    model_name: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float = 3.0,
) -> dict[str, Any]:
    """Probe local Ollama daemon and verify whether the configured model is installed."""
    target_model = (model_name or settings.OLLAMA_MODEL).strip()
    try:
        resolved_url = validate_local_ollama_url(base_url)
    except OllamaEngineError as exc:
        return {
            "status": "error",
            "reachable": False,
            "model_available": False,
            "configured_model": target_model,
            "installed_models": [],
            "base_url": base_url or settings.OLLAMA_BASE_URL,
            "error_code": exc.code,
            "detail": exc.message,
            "remediation": exc.remediation,
        }

    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            resp = client.get(f"{resolved_url}/api/tags")
            resp.raise_for_status()
            payload = resp.json()
    except httpx.ConnectError:
        return {
            "status": "unavailable",
            "reachable": False,
            "model_available": False,
            "configured_model": target_model,
            "installed_models": [],
            "base_url": resolved_url,
            "error_code": "OLLAMA_UNAVAILABLE",
            "detail": "Local Ollama service is not running or not installed on this machine.",
            "remediation": (
                f"Install Ollama for Windows (https://ollama.com/download/windows), "
                f"start Ollama, and run: ollama pull {target_model}"
            ),
        }
    except httpx.TimeoutException:
        return {
            "status": "unavailable",
            "reachable": False,
            "model_available": False,
            "configured_model": target_model,
            "installed_models": [],
            "base_url": resolved_url,
            "error_code": "OLLAMA_TIMEOUT",
            "detail": "Timed out while checking the local Ollama service.",
            "remediation": "Verify Ollama is running (`ollama serve`) and not overloaded on RAM.",
        }
    except Exception as exc:
        return {
            "status": "error",
            "reachable": False,
            "model_available": False,
            "configured_model": target_model,
            "installed_models": [],
            "base_url": resolved_url,
            "error_code": "OLLAMA_ERROR",
            "detail": f"Unable to inspect local Ollama runtime: {exc}",
            "remediation": "Restart the Ollama desktop app or run `ollama serve`.",
        }

    installed = [
        str(m.get("name", "")).strip()
        for m in (payload.get("models") or [])
        if isinstance(m, dict) and m.get("name")
    ]
    has_model = _model_matches(target_model, installed)
    if not has_model:
        return {
            "status": "model_missing",
            "reachable": True,
            "model_available": False,
            "configured_model": target_model,
            "installed_models": installed,
            "base_url": resolved_url,
            "error_code": "OLLAMA_MODEL_NOT_FOUND",
            "detail": f"Ollama is running, but the configured model '{target_model}' is not installed.",
            "remediation": f"Open PowerShell / Command Prompt and run: ollama pull {target_model}",
        }

    return {
        "status": "ready",
        "reachable": True,
        "model_available": True,
        "configured_model": target_model,
        "installed_models": installed,
        "base_url": resolved_url,
        "error_code": None,
        "detail": f"Local Ollama is operational with model '{target_model}'.",
        "remediation": None,
    }


def generate_ollama_chat(
    messages: list[dict[str, str]],
    model_name: str | None = None,
    base_url: str | None = None,
    temperature: float = 0.1,
) -> dict[str, Any]:
    """Invoke local Ollama `/api/chat` with low-RAM settings and strict error reporting.

    Never fabricates a response when Ollama is unreachable or the model is missing.
    """
    target_model = (model_name or settings.OLLAMA_MODEL).strip()
    resolved_url = validate_local_ollama_url(base_url)

    request_body = {
        "model": target_model,
        "messages": messages,
        "stream": False,
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        "options": {
            "temperature": temperature,
            "top_p": 0.85,
            "num_ctx": settings.OLLAMA_NUM_CTX,
            "num_predict": settings.OLLAMA_MAX_TOKENS,
            "repeat_penalty": 1.1,
        },
    }

    try:
        with httpx.Client(timeout=settings.OLLAMA_TIMEOUT_SECONDS) as client:
            resp = client.post(f"{resolved_url}/api/chat", json=request_body)
    except httpx.ConnectError as exc:
        raise OllamaEngineError(
            code="OLLAMA_UNAVAILABLE",
            message=(
                "The local AI engine (Ollama) is not running on this machine. "
                "No answer was generated."
            ),
            remediation=(
                f"Start Ollama on Windows 11 and ensure '{target_model}' is pulled: "
                f"ollama pull {target_model}"
            ),
        ) from exc
    except httpx.TimeoutException as exc:
        raise OllamaEngineError(
            code="OLLAMA_TIMEOUT",
            message=(
                f"Local Ollama model '{target_model}' timed out after "
                f"{int(settings.OLLAMA_TIMEOUT_SECONDS)}s."
            ),
            remediation=(
                "Close memory-heavy apps on your 8 GB RAM laptop or use the lightweight "
                "`qwen2.5:1.5b` model."
            ),
        ) from exc
    except Exception as exc:
        raise OllamaEngineError(
            code="OLLAMA_ERROR",
            message=f"Local Ollama inference failed: {exc}",
            remediation="Check the Ollama service status and try again.",
        ) from exc

    if resp.status_code == 404:
        raise OllamaEngineError(
            code="OLLAMA_MODEL_NOT_FOUND",
            message=f"Local Ollama model '{target_model}' is not installed.",
            remediation=f"Download the model locally with: ollama pull {target_model}",
        )

    if resp.status_code >= 400:
        err_text = ""
        try:
            err_text = str(resp.json().get("error") or "")
        except Exception:
            err_text = resp.text[:300]
        if "not found" in err_text.lower() or "pull" in err_text.lower():
            raise OllamaEngineError(
                code="OLLAMA_MODEL_NOT_FOUND",
                message=f"Local Ollama model '{target_model}' is not available: {err_text}",
                remediation=f"Download the model locally with: ollama pull {target_model}",
            )
        raise OllamaEngineError(
            code="OLLAMA_ERROR",
            message=f"Ollama returned HTTP {resp.status_code}: {err_text or 'Unknown error'}",
            remediation="Inspect Ollama logs or restart Ollama.",
        )

    data = resp.json()
    from backend.ai_engine.prompts import extract_text_from_unknown

    message_obj = data.get("message") if isinstance(data, dict) else None
    raw_candidate = (
        message_obj.get("content")
        if isinstance(message_obj, dict) and message_obj.get("content") is not None
        else (data.get("response") if isinstance(data, dict) else None)
    )
    if raw_candidate is None and isinstance(data, dict):
        raw_candidate = data.get("answer") or message_obj
    content = extract_text_from_unknown(raw_candidate)
    if not content:
        raise OllamaEngineError(
            code="OLLAMA_EMPTY_RESPONSE",
            message="Local Ollama returned an empty response.",
            remediation=f"Verify model '{target_model}' is healthy by running: ollama run {target_model}",
        )

    return {
        "content": content,
        "model": str((data.get("model") if isinstance(data, dict) else None) or target_model),
        "eval_count": int((data.get("eval_count") if isinstance(data, dict) else 0) or 0),
        "prompt_eval_count": int((data.get("prompt_eval_count") if isinstance(data, dict) else 0) or 0),
        "total_duration_ms": round(float((data.get("total_duration") if isinstance(data, dict) else 0) or 0) / 1_000_000, 1),
    }
