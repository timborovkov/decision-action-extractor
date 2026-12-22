"""Adjacent-chunk deduplication with decision-text + quote-text safeguards."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Callable, List, Optional, Sequence, Tuple

from .schema import ActionItem, DecisionItem, ExtractionResult

SimilarityFn = Callable[[str, str], float]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def default_text_similarity(a: str, b: str) -> float:
    """Fast deterministic token-overlap + sequence similarity in [0, 1]."""
    na = (a or "").strip().lower()
    nb = (b or "").strip().lower()
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ta = set(_TOKEN_RE.findall(na))
    tb = set(_TOKEN_RE.findall(nb))
    jacc = len(ta & tb) / len(ta | tb) if (ta | tb) else 0.0
    seq = SequenceMatcher(None, na, nb).ratio()
    return 0.5 * jacc + 0.5 * seq


def owners_compatible(owner_a: str, owner_b: str) -> bool:
    """Return True if two action owners match on whole-word tokens or one is Unassigned."""
    a = (owner_a or "").strip().lower().lstrip("@")
    b = (owner_b or "").strip().lower().lstrip("@")
    if not a or not b or a == "unassigned" or b == "unassigned":
        return True
    if a == b:
        return True
    ta = set(_TOKEN_RE.findall(a))
    tb = set(_TOKEN_RE.findall(b))
    if not ta or not tb:
        return False
    # Exact token subset only (e.g. "Alice" and "Alice Smith"), never substring ("Al" in "Alice").
    return ta.issubset(tb) or tb.issubset(ta)


def _pick_more_specific(a: str, b: str) -> str:
    ca, cb = (a or "").strip(), (b or "").strip()
    if not ca or ca.lower() == "unassigned":
        return cb or ca
    if not cb or cb.lower() == "unassigned":
        return ca
    return cb if len(cb) >= len(ca) else ca


def merge_chunk_extractions(
    chunk_results: Sequence[ExtractionResult],
    sim_fn: Optional[SimilarityFn] = None,
    decision_threshold: float = 0.78,
    quote_threshold: float = 0.75,
    high_decision_threshold: float = 0.88,
    action_threshold: float = 0.78,
    question_threshold: float = 0.80,
) -> ExtractionResult:
    """Merge extractions across ordered transcript chunks.

    Invariants:
    - Never merges two items extracted from the same chunk.
    - Only merges duplicates between adjacent chunks (chunk_idx - prev_idx == 1).
    - Decisions require BOTH decision similarity >= decision_threshold AND
      quote similarity >= quote_threshold (or very high decision similarity >= high_decision_threshold)
      so two distinct decisions quoting the same boilerplate vote line are never collapsed.
    """
    score = sim_fn or default_text_similarity

    kept_decisions: List[Tuple[int, DecisionItem]] = []
    kept_actions: List[Tuple[int, ActionItem]] = []
    kept_questions: List[Tuple[int, str]] = []

    for chunk_idx, res in enumerate(chunk_results):
        # 1. Decisions (cross-chunk adjacent only, decision-text + quote check).
        for dec in res.decisions:
            merged_idx: Optional[int] = None
            for i, (prev_chunk, prev_dec) in enumerate(kept_decisions):
                if chunk_idx - prev_chunk != 1:
                    continue
                dec_sim = score(prev_dec.decision, dec.decision)
                quote_sim = score(prev_dec.source_quote, dec.source_quote)
                if (dec_sim >= decision_threshold and quote_sim >= quote_threshold) or (
                    dec_sim >= high_decision_threshold
                ):
                    merged_idx = i
                    break
            if merged_idx is not None:
                # Keep the later chunk's wording (typically has fuller context).
                kept_decisions[merged_idx] = (chunk_idx, dec)
            else:
                kept_decisions.append((chunk_idx, dec))

        # 2. Action items (cross-chunk adjacent only, owner-compatible).
        for act in res.action_items:
            merged_idx = None
            for i, (prev_chunk, prev_act) in enumerate(kept_actions):
                if chunk_idx - prev_chunk != 1:
                    continue
                if not owners_compatible(prev_act.owner, act.owner):
                    continue
                if score(prev_act.task, act.task) >= action_threshold:
                    merged_idx = i
                    break
            if merged_idx is not None:
                _, prev_act = kept_actions[merged_idx]
                merged_item = ActionItem(
                    task=act.task if len(act.task) >= len(prev_act.task) else prev_act.task,
                    owner=_pick_more_specific(prev_act.owner, act.owner),
                    due_or_context=_pick_more_specific(prev_act.due_or_context, act.due_or_context),
                )
                kept_actions[merged_idx] = (chunk_idx, merged_item)
            else:
                kept_actions.append((chunk_idx, act))

        # 3. Open questions (cross-chunk adjacent only).
        for q in res.open_questions:
            merged_idx = None
            for i, (prev_chunk, prev_q) in enumerate(kept_questions):
                if chunk_idx - prev_chunk != 1:
                    continue
                if score(prev_q, q) >= question_threshold:
                    merged_idx = i
                    break
            if merged_idx is not None:
                kept_questions[merged_idx] = (chunk_idx, q)
            else:
                kept_questions.append((chunk_idx, q))

    return ExtractionResult(
        decisions=[d for _, d in kept_decisions],
        action_items=[a for _, a in kept_actions],
        open_questions=[q for _, q in kept_questions],
    )
