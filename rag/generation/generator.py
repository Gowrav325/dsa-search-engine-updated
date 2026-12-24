"""LLM-based grounded RAG generation and strict output validation."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from rag.generation.prompt import SYSTEM_PROMPT, build_user_prompt


def _strip_json_fences(raw_text: str) -> str:
    text = (raw_text or "").strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def validate_generation_output(
    parsed: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate LLM JSON output against retrieved candidates."""
    candidate_map = {c["id"]: c for c in candidates if c.get("id")}
    answer = parsed.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        answer = "No summary generated."

    raw_recs = parsed.get("recommendations")
    if not isinstance(raw_recs, list):
        raw_recs = []

    validated_recs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for rec in raw_recs:
        if not isinstance(rec, dict):
            continue
        pid = rec.get("problem_id")
        if not isinstance(pid, str) or pid not in candidate_map or pid in seen_ids:
            continue

        source = candidate_map[pid]
        rec_url = rec.get("url")
        # Reject mismatched non-empty URLs; otherwise enforce exact source URL
        if isinstance(rec_url, str) and rec_url.strip() and rec_url.strip() != source["url"]:
            continue

        reason = rec.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            reason = f"Matched problem '{source.get('title', pid)}' from retrieved results."

        concepts = rec.get("concepts")
        if not isinstance(concepts, list):
            concepts = []
        concepts = [str(c).strip() for c in concepts if str(c).strip()]

        validated_recs.append(
            {
                "problem_id": pid,
                "reason": reason.strip(),
                "concepts": concepts,
                "url": source["url"],
            }
        )
        seen_ids.add(pid)

    return {
        "answer": answer.strip(),
        "recommendations": validated_recs,
    }


def _resolve_provider_config() -> dict[str, str] | None:
    provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    api_key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or ""
    ).strip()

    if not api_key:
        return None

    if provider == "auto":
        if os.getenv("GEMINI_API_KEY") and not os.getenv("OPENAI_API_KEY") and not os.getenv("LLM_API_KEY"):
            provider = "gemini"
        else:
            provider = "openai"

    if provider == "gemini":
        return {
            "provider": "gemini",
            "api_key": api_key,
            "model": os.getenv("LLM_MODEL", "gemini-3.5-flash-lite"),
            "base_url": os.getenv(
                "LLM_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta",
            ).rstrip("/"),
        }

    return {
        "provider": "openai",
        "api_key": api_key,
        "model": os.getenv("LLM_MODEL", "gpt-4o-mini"),
        "base_url": os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
    }


def _call_openai_compatible(
    cfg: dict[str, str],
    user_prompt: str,
    timeout: float,
) -> str:
    url = f"{cfg['base_url']}/chat/completions"
    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": cfg["model"],
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]


def _call_gemini(
    cfg: dict[str, str],
    user_prompt: str,
    timeout: float,
) -> str:
    url = f"{cfg['base_url']}/models/{cfg['model']}:generateContent"
    headers = {
        "x-goog-api-key": cfg["api_key"],
        "Content-Type": "application/json",
    }
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]


def generate_grounded_response(
    query: str,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate a grounded RAG response for retrieved candidates."""
    if not candidates:
        return {
            "llm_configured": bool(_resolve_provider_config()),
            "answer": "No matching problems were retrieved for your query.",
            "recommendations": [],
        }

    cfg = _resolve_provider_config()
    if cfg is None:
        return {
            "llm_configured": False,
            "answer": (
                "LLM generation is not configured (set LLM_API_KEY, OPENAI_API_KEY, or "
                "GEMINI_API_KEY to enable AI explanations). Showing retrieved problems below."
            ),
            "recommendations": [],
        }

    timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "25"))
    user_prompt = build_user_prompt(query, candidates)

    try:
        if cfg["provider"] == "gemini":
            raw_output = _call_gemini(cfg, user_prompt, timeout)
        else:
            raw_output = _call_openai_compatible(cfg, user_prompt, timeout)

        parsed = json.loads(_strip_json_fences(raw_output))
        validated = validate_generation_output(parsed, candidates)
        return {
            "llm_configured": True,
            "provider": cfg["provider"],
            "model": cfg["model"],
            **validated,
        }
    except Exception as exc:
        return {
            "llm_configured": True,
            "error": f"Generation failed: {type(exc).__name__}",
            "answer": "AI explanation could not be generated right now. Showing retrieved problems below.",
            "recommendations": [],
        }
