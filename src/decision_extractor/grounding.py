"""Verbatim quote grounding (with negation guard) and action-owner grounding."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Iterable, List, Optional, Sequence, Set, Tuple

from .schema import ActionItem, DecisionItem

_TOKEN_RE = re.compile(r"[a-z0-9']+")

_NEGATION_TOKENS: Set[str] = {
    "no",
    "not",
    "never",
    "none",
    "neither",
    "nor",
    "without",
    "dont",
    "don't",
    "doesnt",
    "doesn't",
    "didnt",
    "didn't",
    "wont",
    "won't",
    "wouldnt",
    "wouldn't",
    "cant",
    "can't",
    "cannot",
    "couldnt",
    "couldn't",
    "shouldnt",
    "shouldn't",
    "isnt",
    "isn't",
    "arent",
    "aren't",
    "wasnt",
    "wasn't",
    "werent",
    "weren't",
    "havent",
    "haven't",
    "hasnt",
    "hasn't",
    "hadnt",
    "hadn't",
}

_DEFAULT_ALLOWED_ROLES: Set[str] = {
    "unassigned",
    "team",
    "all",
    "everyone",
    "chair",
    "city clerk",
    "clerk",
    "council president",
    "committee",
    "speaker 1",
    "speaker 2",
    "speaker 3",
    "engineering",
    "product",
    "design",
    "legal",
    "finance",
    "marketing",
    "sales",
    "ops",
    "operations",
    "security",
    "infra",
    "support",
    "hr",
    "recruiting",
}


def _tokens(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _negation_signature(text: str) -> List[str]:
    """Return sorted negation tokens present in text."""
    return sorted(t for t in _tokens(text) if t in _NEGATION_TOKENS)


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def find_grounded_quote(
    quote: str,
    source_text: str,
    min_ratio: float = 0.88,
    min_jaccard: float = 0.85,
    min_words: int = 3,
    min_chars: int = 12,
) -> Optional[str]:
    """Verify or strictly snap a decision quote to a verbatim span in source_text.

    Rejects:
    - empty or trivially short quotes (fewer than min_words AND fewer than min_chars)
    - fuzzy snaps below min_ratio or min_jaccard
    - fuzzy snaps that alter negation polarity (e.g. "will launch" vs "will not launch")
    """
    q_norm = _normalize_ws(quote)
    if not q_norm:
        return None

    q_toks = _tokens(q_norm)
    if len(q_toks) < min_words and len(q_norm) < min_chars:
        return None

    src_norm = _normalize_ws(source_text)
    if not src_norm:
        return None

    # 1. Exact case-insensitive substring match -> return verbatim slice.
    idx = src_norm.lower().find(q_norm.lower())
    if idx != -1:
        return src_norm[idx : idx + len(q_norm)]

    # 2. Strict word-window fuzzy snap with token Jaccard + negation-polarity check.
    src_words = list(re.finditer(r"\S+", src_norm))
    q_word_count = len(q_norm.split())
    if not src_words or q_word_count == 0:
        return None

    q_lower = q_norm.lower()
    q_tok_set = set(q_toks)
    q_neg = _negation_signature(q_norm)

    best_span: Optional[str] = None
    best_score = 0.0

    lo_w = max(1, q_word_count - 2)
    hi_w = min(len(src_words), q_word_count + 2)

    for wlen in range(lo_w, hi_w + 1):
        for i in range(0, len(src_words) - wlen + 1):
            span = src_norm[src_words[i].start() : src_words[i + wlen - 1].end()]
            span_toks = _tokens(span)
            if not span_toks:
                continue
            span_tok_set = set(span_toks)
            union = len(q_tok_set | span_tok_set)
            if union == 0:
                continue
            jaccard = len(q_tok_set & span_tok_set) / union
            if jaccard < min_jaccard:
                continue
            # Reject negation flips such as "will launch" -> "will not launch".
            if _negation_signature(span) != q_neg:
                continue
            ratio = SequenceMatcher(None, q_lower, span.lower()).ratio()
            if ratio >= min_ratio and ratio > best_score:
                best_score = ratio
                best_span = span

    return best_span


def ground_decisions(
    decisions: Sequence[DecisionItem],
    source_text: str,
    min_ratio: float = 0.88,
    min_jaccard: float = 0.85,
) -> Tuple[List[DecisionItem], List[DecisionItem]]:
    """Keep decisions whose quotes ground in source_text; return (kept, dropped)."""
    kept: List[DecisionItem] = []
    dropped: List[DecisionItem] = []
    for item in decisions:
        snapped = find_grounded_quote(
            item.source_quote,
            source_text,
            min_ratio=min_ratio,
            min_jaccard=min_jaccard,
        )
        if snapped is None:
            dropped.append(item)
        else:
            kept.append(DecisionItem(decision=item.decision, source_quote=snapped))
    return kept, dropped


def owner_is_grounded(
    owner: str,
    source_text: str,
    allowed_roles: Optional[Iterable[str]] = None,
) -> bool:
    """Return True if owner appears on a word boundary in source_text or is an allowed role."""
    clean = (owner or "").strip()
    if not clean:
        return False

    roles = _DEFAULT_ALLOWED_ROLES if allowed_roles is None else {r.lower() for r in allowed_roles}
    lower = clean.lower().lstrip("@")
    if lower in roles:
        return True

    # Handle generic "Speaker N" labels if present in source.
    if re.fullmatch(r"speaker\s+\d+", lower):
        return bool(re.search(rf"\b{re.escape(lower)}\b", source_text, re.IGNORECASE))

    # Full owner phrase match on word boundaries (allows @handle or plain name).
    if re.search(rf"(?<![A-Za-z0-9_]){re.escape(lower)}(?![A-Za-z0-9_])", source_text, re.IGNORECASE):
        return True

    # For multi-word names like "Alice Smith", require every substantial name part
    # OR at least a distinctive first/last name token (>=3 chars) on word boundaries.
    parts = [p for p in re.findall(r"[A-Za-z0-9_-]+", lower) if len(p) >= 3]
    if not parts:
        return False

    # Require at least one full name token (>=3 chars) to appear on word boundaries
    # AND reject multi-word hallucinated full names where a surname is fabricated.
    hits = [
        bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(p)}(?![A-Za-z0-9_])", source_text, re.IGNORECASE))
        for p in parts
    ]
    if len(parts) == 1:
        return hits[0]
    # For multi-part names (e.g. "Elizabeth Sager"), require all parts to appear in the text
    # so the model cannot attach a memorized surname from training data.
    return all(hits)


def ground_action_owners(
    action_items: Sequence[ActionItem],
    source_text: str,
    allowed_roles: Optional[Iterable[str]] = None,
) -> Tuple[List[ActionItem], List[Tuple[str, str]]]:
    """Downgrade hallucinated owners not grounded in source_text to 'Unassigned'.

    Returns (grounded_items, reassigned_log) where reassigned_log contains
    (task, original_owner) tuples for transparency.
    """
    grounded: List[ActionItem] = []
    reassigned: List[Tuple[str, str]] = []

    for item in action_items:
        owner = (item.owner or "").strip() or "Unassigned"
        if owner_is_grounded(owner, source_text, allowed_roles=allowed_roles):
            grounded.append(
                ActionItem(
                    task=item.task,
                    owner=owner,
                    due_or_context=item.due_or_context,
                )
            )
        else:
            reassigned.append((item.task, owner))
            grounded.append(
                ActionItem(
                    task=item.task,
                    owner="Unassigned",
                    due_or_context=item.due_or_context,
                )
            )
    return grounded, reassigned
