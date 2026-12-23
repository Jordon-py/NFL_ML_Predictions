"""The shared Ollama transport. One caller budget, one destination, no raw upstream errors."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import ollama
from dotenv import load_dotenv

if not os.getenv("DYNO"):
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")

log = logging.getLogger(__name__)
CLOUD = "https://ollama.com"
LOCAL = "http://localhost:11434"
FALLBACK_MODEL = "gemma4:e4b"
# Per-worker diagnostics contain no prompts, credentials, user IDs, or model text.
_last_call = {}
_retry_after = {}
_starts = deque()
_active = 0


def _split_env_list(raw):
    return list(dict.fromkeys(s for item in (raw or "").split(",") if (s := item.strip().strip("'\""))))


def _normalize_ollama_host(raw):
    value = (raw or "").strip().strip("'\"").rstrip("/")
    if not value:
        return None
    try:
        url = urlsplit(value)
        port = url.port
    except ValueError:
        return None
    if (url.scheme not in {"http", "https"} or url.username is not None or url.password is not None
            or url.path.lower() not in ("", "/api", "/api/chat") or url.query or url.fragment):
        return None
    if url.hostname == "ollama.com" and port in (None, 443, 80):
        return CLOUD
    if url.hostname in ("localhost", "127.0.0.1", "::1"):
        name = "[::1]" if url.hostname == "::1" else url.hostname
        return f"{url.scheme}://{name}:{port or 11434}"
    return None


def _primary_model():
    return (_split_env_list(os.getenv("OLLAMA_MODEL")) or ["gemma4:31b-cloud"])[0]


def _key(api_key=None):
    value = os.getenv("OLLAMA_API_KEY", "") if api_key is None else api_key
    return value.strip().strip("'\"")


def ollama_host_candidates(primary_host=None, model=None, api_key=None):
    """Prefer direct HTTPS for cloud-tagged models. Never silently retry on another host."""
    raw = _split_env_list(primary_host or os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_HOST"))
    hosts = list(dict.fromkeys(h for r in raw if (h := _normalize_ollama_host(r))))
    cloud_model = (model or _primary_model()).endswith(("-cloud", ":cloud"))
    if os.getenv("DYNO"):
        return [CLOUD]
    if _key(api_key) and (cloud_model or not raw):
        return [CLOUD] + [h for h in hosts if h != CLOUD]
    if raw and not hosts:
        return []  # Fail closed on unrecognized destinations.
    return hosts or [LOCAL]


def _seconds(value):
    try:
        n = float(value)
        if math.isfinite(n) and n > 0:
            return min(n, 18.0)
    except (TypeError, ValueError):
        pass
    return 15.0


def _wire_model(model, host):
    # The local CLI's cloud marker isn't part of a hosted /api/tags model ID.
    if host == CLOUD:
        model = model.removesuffix("-cloud").removesuffix(":cloud")
    return model if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,99}", model) else ""


def model_candidates(primary_model, host=None):
    host = host or OLLAMA_HOST
    configured = [primary_model, *_split_env_list(os.getenv("OLLAMA_MODEL"))]
    if host == CLOUD:
        configured = [m for m in configured if m != FALLBACK_MODEL or m == primary_model]
    else:
        configured.append(FALLBACK_MODEL)
    return list(dict.fromkeys(m for raw in configured if (m := _wire_model(raw, host))))[:3]


OLLAMA_MODEL = _primary_model()
OLLAMA_HOST = next(iter(ollama_host_candidates(model=OLLAMA_MODEL)), "")
OLLAMA_TIMEOUT = _seconds(os.getenv("OLLAMA_TIMEOUT_S"))


class OllamaClient:
    """Compatibility wrapper for the pinned Ollama Python SDK."""
    def __init__(self, host=None, model=None, timeout_s=None, api_key=None):
        self.model = model or _primary_model()
        self.host = (_normalize_ollama_host(host) if host else
                     next(iter(ollama_host_candidates(model=self.model, api_key=api_key)), None))
        if not self.host:
            raise ValueError("Unsupported Ollama destination")
        self.timeout_s = _seconds(timeout_s if timeout_s is not None else os.getenv("OLLAMA_TIMEOUT_S"))
        key = _key(api_key) if self.host == CLOUD else ""
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.client = ollama.AsyncClient(host=self.host, timeout=self.timeout_s, headers=headers,
                                         follow_redirects=False)
        # SDK 0.6.x auto-adds the environment key even for localhost.
        if not key:
            self.client._client.headers.pop("authorization", None)


def status():
    """No inference, network traffic or secret lookups beyond configuration presence."""
    model = _primary_model()
    host = next(iter(ollama_host_candidates(model=model)), None)
    wire = _wire_model(model, host)
    problem = ("invalid_configuration" if not host or not wire else
               "missing_key" if host == CLOUD and not _key() else None)
    last = _last_call.get(host)
    return {
        "provider": "ollama_cloud" if host == CLOUD else "ollama_local" if host else None,
        "model": wire or None,
        "configured": problem is None,
        "status": "unconfigured" if problem else "untested" if not last else
                  "available" if last["ok"] else "degraded",
        "error_code": problem or (last or {}).get("error_code"),
        "last_checked": (last or {}).get("at"),
        "last_latency_ms": (last or {}).get("latency_ms"),
        "last_model": (last or {}).get("model"),
    }


def strip_code_fences(text):
    cleaned = (text or "").strip()
    fence = chr(96) * 3
    if cleaned.startswith(fence):
        cleaned = cleaned[3:].removeprefix("json").strip().removesuffix(fence)
    return cleaned.strip()


def ollama_unavailable_reply(errors=None):
    return "AI commentary is unavailable right now. The score forecast is unchanged."


async def chat_once(*, messages, host=None, model=None, timeout_s=None, api_key=None):
    """Non-streaming, bounded and cancelable. Only retry configured models on 404 or 5xx."""
    global _active
    started = time.monotonic()
    budget = _seconds(timeout_s if timeout_s is not None else os.getenv("OLLAMA_TIMEOUT_S"))
    primary = model or _primary_model()
    target = next(iter(ollama_host_candidates(host, primary, api_key)), None)
    candidates = model_candidates(primary, target)
    candidate = candidates[0] if candidates else None

    def finish(code=None, text="", *, record=True):
        info = {"ok": not code, "model": candidate, "latency_ms": round(1000 * (time.monotonic() - started)),
                "error_code": code}
        if record:
            _last_call[target] = {**info, "at": datetime.now(timezone.utc).isoformat()}
        if code:
            log.info("Ollama unavailable (%s)", code)
            return {**info, "error": code, "host": target}
        return {**info, "content": text, "host": target}

    if not target or not candidates:
        return finish("invalid_configuration")
    if target == CLOUD and not _key(api_key):
        return finish("missing_key")
    if not messages or sum(len(str(m.get("content", ""))) for m in messages) > 16000:
        return finish("input_limit", record=False)
    until, reason = _retry_after.get(target, (0, None))
    if until > started:
        return finish(reason, record=False)

    # Bound work on this public API without keeping IPs or account identifiers.
    while _starts and _starts[0] <= started - 60:
        _starts.popleft()
    if _active >= 4 or (target == CLOUD and len(_starts) >= 60):
        return finish("busy", record=False)
    if target == CLOUD:
        _starts.append(started)
    _active += 1
    try:
        async with asyncio.timeout(budget):
            for candidate in candidates:
                remaining = budget - (time.monotonic() - started)
                if remaining <= 0:
                    return finish("timeout")
                try:
                    sdk = OllamaClient(target, candidate, remaining, api_key).client
                    async with sdk._client as session:
                        # Preserve the retry window before the SDK discards the HTTP headers.
                        async def backoff(response):
                            if response.status_code == 429:
                                raw = response.headers.get("retry-after", "")
                                delay = int(raw) if raw.isdigit() and len(raw) <= 9 else 30
                                _retry_after[target] = (time.monotonic() + delay, "rate_limited")
                            elif response.status_code == 402:
                                # One failed request can otherwise repeat across an entire slate.
                                _retry_after[target] = (time.monotonic() + 60, "usage_required")
                        session.event_hooks["response"].append(backoff)
                        reply = await sdk.chat(
                            model=candidate, messages=messages, stream=False,
                            think=False if candidate.startswith("gemma4") else None,
                            options={"temperature": 0.2, "num_predict": 384},
                        )
                    content = (reply.message.content or "").strip()
                    if (not content or len(content) > 3000 or reply.done is False
                            or reply.done_reason == "length" or reply.message.role != "assistant"
                            or "<think" in content.lower()):
                        return finish("invalid_response")
                    return finish(text=content)
                except ollama.ResponseError as exc:
                    n = exc.status_code
                    if (n == 404 or n in (500, 502, 503, 504)) and candidate != candidates[-1]:
                        continue
                    return finish({400: "invalid_request", 401: "unauthorized", 402: "usage_required",
                                   403: "forbidden", 404: "model_unavailable", 413: "input_limit",
                                   429: "rate_limited"}.get(n, "provider_error"))
    except (TimeoutError, httpx.TimeoutException):
        return finish("timeout")
    except (ConnectionError, httpx.HTTPError):
        return finish("connection")
    except (ValueError, TypeError, AttributeError):
        return finish("invalid_response")
    except Exception:
        return finish("provider_error")
    finally:
        _active -= 1


def build_explanation_prompt(pred):
    from backend.ollama.coach import forecast_facts
    return "Explain this forecast briefly. Keep the supplied winner and numbers unchanged.\n" + json.dumps(forecast_facts(pred))


async def explain_prediction(pred, host=None, model=None, timeout_s=None, api_key=None):
    """Compatibility API. Narrative only, never allow LLM-supplied prediction fields."""
    result = await chat_once(host=host, model=model, timeout_s=timeout_s, api_key=api_key, messages=[
        {"role": "system", "content": "Use only the supplied model forecast. Give a short explanation and acknowledge uncertainty."},
        {"role": "user", "content": build_explanation_prompt(pred)},
    ])
    return {"used_llm": result["ok"], "model": result.get("model"), "latency_ms": result["latency_ms"],
            "error": result.get("error"), "explanation": result.get("content"), "bullets": [], "caveats": []}


async def chat_messages(messages, system_prompt=None, host=None, model=None, timeout_s=None, api_key=None):
    from backend.ollama.coach import SYSTEM
    turns = [{"role": m["role"], "content": str(m.get("content") or "").strip()}
             for m in messages if m.get("role") in {"user", "assistant"} and str(m.get("content") or "").strip()]
    if not turns:
        return {"used_llm": False, "error": "no messages to send", "model": model or _primary_model()}
    result = await chat_once(host=host, model=model, timeout_s=timeout_s, api_key=api_key,
                             messages=[{"role": "system", "content": system_prompt or SYSTEM}, *turns[-6:]])
    return {"used_llm": result["ok"], "model": result.get("model"), "latency_ms": result["latency_ms"],
            "reply": result.get("content"), "error": result.get("error")}
