"""Dataset preparation and normalization for the Hybrid RAG DSA Problem Search Engine."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_CORPUS_PATH = Path("corpus/all_problems.json")
DEFAULT_OUTPUT_PATH = Path("data/processed/problems.json")


def detect_platform(record: dict[str, Any]) -> str:
    """Determine platform name from record metadata or URL."""
    existing = str(record.get("platform") or "").strip().lower()
    if existing == "leetcode":
        return "LeetCode"
    if existing == "codeforces":
        return "Codeforces"

    url = str(record.get("url") or "").lower()
    if "leetcode.com" in url:
        return "LeetCode"
    if "codeforces.com" in url:
        return "Codeforces"
    return "Unknown"


def generate_stable_id(platform: str, url: str) -> str:
    """Generate a stable, deterministic ID from platform and URL."""
    clean_url = (url or "").strip()
    parsed = urlparse(clean_url)
    path = parsed.path.strip("/")
    plat_prefix = platform.lower()

    if plat_prefix == "leetcode":
        match = re.search(r"problems/([^/]+)", path)
        if match:
            return f"leetcode:{match.group(1).lower()}"

    if plat_prefix == "codeforces":
        match = re.search(r"problemset/problem/([^/]+)/([^/]+)", path)
        if match:
            return f"codeforces:{match.group(1)}_{match.group(2).upper()}"
        match_contest = re.search(r"contest/([^/]+)/problem/([^/]+)", path)
        if match_contest:
            return f"codeforces:{match_contest.group(1)}_{match_contest.group(2).upper()}"

    digest = hashlib.sha256(clean_url.encode("utf-8")).hexdigest()[:12]
    return f"{plat_prefix}:{digest}"


def build_retrieval_text(title: str, description: str) -> str:
    """Construct retrieval_text from title and description without irrelevant metadata."""
    clean_title = (title or "").strip()
    clean_desc = (description or "").strip()
    if clean_desc:
        return f"{clean_title}\n\n{clean_desc}" if clean_title else clean_desc
    return clean_title


def normalize_record(record: dict[str, Any]) -> dict[str, str]:
    """Normalize a single raw problem record while preserving original fields."""
    title = record.get("title") if record.get("title") is not None else ""
    url = record.get("url") if record.get("url") is not None else ""
    description = record.get("description") if record.get("description") is not None else ""

    if not isinstance(title, str):
        title = str(title)
    if not isinstance(url, str):
        url = str(url)
    if not isinstance(description, str):
        description = str(description)

    platform = detect_platform(record)
    problem_id = generate_stable_id(platform, url)
    retrieval_text = build_retrieval_text(title, description)

    return {
        "id": problem_id,
        "title": title,
        "url": url,
        "platform": platform,
        "description": description,
        "retrieval_text": retrieval_text,
    }


def prepare_dataset(
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> list[dict[str, str]]:
    """Load raw corpus, normalize all records, validate uniqueness, and save to disk."""
    with corpus_path.open("r", encoding="utf-8") as f:
        raw_records = json.load(f)

    if not isinstance(raw_records, list):
        raise ValueError(f"Expected a JSON array in {corpus_path}")

    normalized: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    for idx, raw in enumerate(raw_records):
        item = normalize_record(raw)
        if item["id"] in seen_ids:
            raise ValueError(
                f"Duplicate stable ID '{item['id']}' at index {idx} for URL {item['url']}"
            )
        seen_ids.add(item["id"])
        normalized.append(item)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(normalized, f, indent=2, ensure_ascii=False)

    return normalized


if __name__ == "__main__":
    records = prepare_dataset()
    empty_desc_count = sum(1 for r in records if not r["description"].strip())
    print(f"Normalized {len(records)} records -> {DEFAULT_OUTPUT_PATH}")
    print(f"Records with empty description (using title as retrieval_text): {empty_desc_count}")
