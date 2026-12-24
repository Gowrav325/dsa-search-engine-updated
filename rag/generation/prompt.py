"""Prompt construction and grounding rules for RAG generation."""

from __future__ import annotations

import json
from typing import Any

SYSTEM_PROMPT = """You are a Data Structures and Algorithms (DSA) problem assistant.
You must answer strictly based on the retrieved problem records provided in the user message.

STRICT GROUNDING RULES:
1. Never invent problem titles, problem IDs, or problem URLs.
2. Never fabricate difficulty levels or tags if they are not explicitly present in the retrieved records.
3. Do not claim a problem uses a particular algorithm or data structure unless supported by its description or explicitly stated metadata.
4. Clearly distinguish any inferred conceptual relationships from explicitly documented information in the problem text.
5. If the retrieved problems do not sufficiently match the user's query, explicitly state that limitation in "answer" and only recommend genuinely relevant records.
6. Suggest a solving order only when justified by the descriptions.
7. Output ONLY valid JSON matching this exact schema (no markdown fences, no extra text):
{
  "answer": "Concise grounded summary, limitations if any, and suggested solving order when justified.",
  "recommendations": [
    {
      "problem_id": "exact id from retrieved records",
      "reason": "Why this problem matches the query based on its description/title",
      "concepts": ["concept1", "concept2"],
      "url": "exact url from retrieved records"
    }
  ]
}"""


def build_context_records(
    candidates: list[dict[str, Any]],
    max_desc_chars: int = 1200,
) -> list[dict[str, Any]]:
    """Build a compact, strictly grounded context list from retrieved candidates."""
    context: list[dict[str, Any]] = []
    for item in candidates:
        record: dict[str, Any] = {
            "id": item.get("id", ""),
            "title": item.get("title", ""),
            "platform": item.get("platform", ""),
            "url": item.get("url", ""),
            "description": (item.get("description") or "").strip()[:max_desc_chars],
        }
        if item.get("difficulty"):
            record["difficulty"] = item["difficulty"]
        if item.get("tags"):
            record["tags"] = item["tags"]
        context.append(record)
    return context


def build_user_prompt(query: str, candidates: list[dict[str, Any]]) -> str:
    """Build the user prompt containing the query and retrieved problem records."""
    context = build_context_records(candidates)
    return (
        f"User Query: {query}\n\n"
        f"Retrieved Problem Records ({len(context)}):\n"
        f"{json.dumps(context, indent=2, ensure_ascii=False)}"
    )
