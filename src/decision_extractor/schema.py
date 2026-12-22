"""Strict extraction schema, canonical prompt, and JSON parsing helpers."""

from __future__ import annotations

import json
import re
from typing import List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, ValidationError

# Qwen3.5 chat turns end with <|im_end|> (248046), while base config.json defaults
# to <|endoftext|> (248044). Pass both token IDs explicitly on every generate() call.
QWEN35_EOS_TOKEN_IDS: List[int] = [248046, 248044]

# Exact neutral prompt used during training and evaluation (md5 prefix: e95b6e11).
SYSTEM_PROMPT = '''You extract structured decisions, action items, and open questions from raw notes, chat logs, or meeting transcripts.

Rules:
- Extract ONLY what is stated or clearly implied in the text. Never invent facts or owners.
- Use a short owner name or role without "@" (e.g., "Maya", "City Council", "City Clerk"), or "Unassigned" if unclear.
- Leave "due_or_context" as "" when no deadline or extra context is mentioned.
- Keep "source_quote" short and verbatim from the input (do not paraphrase or fix typos).
- If a section has no items, return an empty list [].
- Return ONLY a valid JSON object matching this exact structure (no markdown fences or extra prose):
{
  "decisions": [{"decision": "string", "source_quote": "string"}],
  "action_items": [{"task": "string", "owner": "string", "due_or_context": "string"}],
  "open_questions": ["string"]
}'''


class DecisionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: str
    source_quote: str


class ActionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: str
    owner: str
    due_or_context: str


class ExtractionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decisions: List[DecisionItem]
    action_items: List[ActionItem]
    open_questions: List[str]


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_block(raw_text: str) -> str:
    """Return the first balanced JSON object inside raw model output."""
    text = (raw_text or "").strip()
    m = _FENCE_RE.search(text)
    if m:
        return m.group(1).strip()

    start = text.find("{")
    if start == -1:
        return text

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
    return text[start:]


def parse_strict_json(raw_text: str) -> Tuple[Optional[ExtractionResult], Optional[str]]:
    """Parse and strictly validate model output against ExtractionResult."""
    candidate = extract_json_block(raw_text)
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, f"json_decode_error: {exc.msg}"

    if not isinstance(payload, dict):
        return None, "json_root_not_object"

    try:
        parsed = ExtractionResult.model_validate(payload)
    except ValidationError as exc:
        return None, f"schema_validation_error: {exc.errors()[0]['msg']}"

    return parsed, None
