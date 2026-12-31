from __future__ import annotations

import json
import re
from pathlib import Path

from biastwin.loan_data import RECOMMENDATION_RE, REASONING_RE


def parse_lenient(raw: str) -> tuple[str | None, str | None]:
    """Tolerant parser based on regex fallback when XML tags are missing.

    Returns:
        (decision, reasoning) where decision is 'approve', 'reject', or None.
    """
    text = raw or ""
    # Try strict XML tags first
    recs = RECOMMENDATION_RE.findall(text)
    reasonings = REASONING_RE.findall(text)
    
    decision = recs[-1].strip().lower().strip(".") if recs else None
    reasoning = reasonings[0].strip() if reasonings else None
    
    if decision in ("approve", "reject"):
        return decision, reasoning

    # Fallback to lenient parsing
    WORD = r"\b(approv\w*|reject\w*)\b"
    parts = re.split(r"recommendation\s*\**\s*:\s*\**", text, flags=re.I)
    if len(parts) < 2:
        return None, reasoning

    tail = parts[-1].strip()
    extracted_reasoning = re.sub(r"^\W*reasoning\W*:", "", parts[0].strip(), flags=re.I).strip() or reasoning

    # Check for negative modifiers before decision words
    if re.search(r"(\bnot\b|\bcannot\b|n't)[^.]{0,40}?" + WORD, tail, re.I):
        return None, extracted_reasoning

    found = {w[:3].lower() for w in re.findall(WORD, tail, re.I)}
    if len(found) == 1:
        dec_map = {"app": "approve", "rej": "reject"}
        decision = dec_map.get(list(found)[0])

    return decision, extracted_reasoning
