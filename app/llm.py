import json
from collections.abc import Iterable, Iterator

import httpx

from app.config import get_settings

Message = dict[str, str]  # {"role": "user" | "assistant", "content": "..."}


class LLMError(RuntimeError):
    """Raised with a message the user can act on (bad key, server down, and so on)."""


def stream_chat(system: str, messages: list[Message], temperature: float = 0.0) -> Iterator[str]:
    """Yield the reply text piece by piece. Temperature 0 keeps answers repeatable."""
    provider = get_settings().llm_provider
    if provider == "gemini":
        return _gemini_stream(system, messages, temperature)
    return _ollama_stream(system, messages, temperature)


def complete(system: str, messages: list[Message], temperature: float = 0.0) -> str:
    return "".join(stream_chat(system, messages, temperature))


# ---- Gemini -------------------------------------------------------------------------

def _to_gemini_contents(messages: list[Message]) -> list[dict]:
    # Gemini calls the assistant role "model".
    role = {"user": "user", "assistant": "model"}
    return [{"role": role[m["role"]], "parts": [{"text": m["content"]}]} for m in messages]


def _gemini_stream(system: str, messages: list[Message], temperature: float) -> Iterator[str]:
    settings = get_settings()
    if settings.gemini_api_key is None:
        raise LLMError("GEMINI_API_KEY is not set. Add it to your .env file.")

    from google import genai  # imported here so Ollama-only setups never need it
    from google.genai import errors, types

    client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())
    config = types.GenerateContentConfig(system_instruction=system, temperature=temperature)
    try:
        for chunk in client.models.generate_content_stream(
            model=settings.gemini_model, contents=_to_gemini_contents(messages), config=config
        ):
            if chunk.text:
                yield chunk.text
    except errors.APIError as exc:
        raise LLMError(
            f"Gemini request failed ({exc.code}): {exc.message}. "
            f"Check GEMINI_API_KEY and GEMINI_MODEL ('{settings.gemini_model}')."
        ) from exc


# ---- Ollama -------------------------------------------------------------------------

def _parse_ollama_lines(lines: Iterable[str]) -> Iterator[str]:
    """Ollama streams one JSON object per line; the text is in message.content."""
    for line in lines:
        if not line.strip():
            continue
        data = json.loads(line)
        if "error" in data:
            raise LLMError(f"Ollama error: {data['error']}")
        text = data.get("message", {}).get("content", "")
        if text:
            yield text
        if data.get("done"):
            return


def _ollama_stream(system: str, messages: list[Message], temperature: float) -> Iterator[str]:
    settings = get_settings()
    payload = {
        "model": settings.ollama_model,
        "messages": [{"role": "system", "content": system}, *messages],
        "stream": True,
        "options": {"temperature": temperature},
    }
    try:
        with httpx.stream(
            "POST", f"{settings.ollama_base_url}/api/chat", json=payload,
            timeout=httpx.Timeout(120.0, connect=5.0),
        ) as response:
            if response.status_code != 200:
                body = response.read().decode("utf-8", "replace")[:200]
                raise LLMError(f"Ollama returned {response.status_code}: {body}")
            yield from _parse_ollama_lines(response.iter_lines())
    except httpx.ConnectError as exc:
        raise LLMError(
            f"Cannot reach Ollama at {settings.ollama_base_url}. Is it running? (ollama serve)"
        ) from exc