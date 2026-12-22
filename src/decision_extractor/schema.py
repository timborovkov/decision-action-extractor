"""Strict extraction schema, canonical prompt, and JSON parsing helpers."""

from __future__ import annotations

import json
import re
from typing import List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, ValidationError

# Qwen3.5 chat turns end with <|im_end|> (248046), while base config.json defaults
# to <|endoftext|> (248044). Pass both token IDs explicitly on every generate() call.
QWEN35_EOS_TOKEN_IDS: List[int] = [248046, 248044]

SYSTEM_PROMPT = """You extract structured decisions, action items, and open questions from a conversation, email thread, or meeting transcript.
Return ONLY valid JSON matching this exact schema (no markdown, no explanation):
{
  "decisions": [{"decision": "...", "source_quote": "..."}],
  "action_items": [{"task": "...", "owner": "...", "due_or_context": "..."}],
  "open_questions": ["..."]
}

Rules:
- Only record a decision when someone explicitly agrees, approves, settles on a choice, or cancels/reverses a prior plan. Do NOT treat brainstorms, unanswered proposals, status updates, or casual banter as decisions.
- Every decision MUST include a verbatim `source_quote` copied directly from the input text.
- Record concrete action items someone commits to or is assigned. Use the person's canonical name as `owner` (or "Unassigned" if no owner is clear). Leave `due_or_context` as "" if no deadline or context is stated.
- Only include unresolved questions in `open_questions`.
- If a category has no items, return an empty list []. If the text is purely banter, kudos, or informational with nothing actionable, return empty lists for all three keys."""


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
