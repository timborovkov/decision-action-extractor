"""Canonical v2_hungarian evaluator with word-boundary owners, due_or_context scoring, and strict gates."""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .dedup import default_text_similarity
from .grounding import find_grounded_quote
from .schema import ActionItem, ExtractionResult, parse_strict_json

EmbedFn = Callable[[Sequence[str]], np.ndarray]

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SYNTHETIC_SOURCES = {"work_chat", "ood_stress"}


def owner_matches(pred_owner: str, gold_owner: str) -> bool:
    """Whole-word owner match (rejects substring collisions like 'Al' in 'Alice')."""
    p = (pred_owner or "").strip().lower().lstrip("@")
    g = (gold_owner or "").strip().lower().lstrip("@")
    if not p or not g:
        return p == g
    if p == g:
        return True
    pt = set(_TOKEN_RE.findall(p))
    gt = set(_TOKEN_RE.findall(g))
    if not pt or not gt:
        return False
    # Allow first-name <-> full-name match (e.g. "Alice" vs "Alice Smith") only on whole tokens.
    return pt.issubset(gt) or gt.issubset(pt)


def _sim_matrix(
    preds: Sequence[str],
    golds: Sequence[str],
    embed_fn: Optional[EmbedFn] = None,
) -> np.ndarray:
    if not preds or not golds:
        return np.zeros((len(preds), len(golds)), dtype=np.float64)
    if embed_fn is not None:
        all_texts = list(preds) + list(golds)
        embs = np.asarray(embed_fn(all_texts), dtype=np.float64)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        embs = embs / norms
        p_emb = embs[: len(preds)]
        g_emb = embs[len(preds) :]
        return np.clip(p_emb @ g_emb.T, 0.0, 1.0)

    mat = np.zeros((len(preds), len(golds)), dtype=np.float64)
    for i, p in enumerate(preds):
        for j, g in enumerate(golds):
            mat[i, j] = default_text_similarity(p, g)
    return mat


def hungarian_semantic_match(
    preds: Sequence[str],
    golds: Sequence[str],
    threshold: float = 0.45,
    embed_fn: Optional[EmbedFn] = None,
) -> Tuple[float, List[Tuple[int, int, float]]]:
    """Optimal 1-to-1 matching via the Hungarian algorithm with a similarity floor.

    Returns (soft_f1, matched_pairs) where matched_pairs is [(pred_i, gold_j, sim), ...].
    """
    if not preds and not golds:
        return 1.0, []
    if not preds or not golds:
        return 0.0, []

    sim = _sim_matrix(preds, golds, embed_fn=embed_fn)
    row_ind, col_ind = linear_sum_assignment(-sim)
    matches: List[Tuple[int, int, float]] = []
    valid_sum = 0.0
    for r, c in zip(row_ind, col_ind):
        s = float(sim[r, c])
        if s >= threshold:
            matches.append((int(r), int(c), s))
            valid_sum += s

    prec = valid_sum / len(preds)
    rec = valid_sum / len(golds)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return f1, matches


def score_action_owners_and_due(
    pred_actions: Sequence[ActionItem],
    gold_actions: Sequence[ActionItem],
    task_threshold: float = 0.72,
    due_threshold: float = 0.50,
    embed_fn: Optional[EmbedFn] = None,
) -> Dict[str, Optional[float]]:
    """Score task-bound owner F1, decoupled matched-pair owner accuracy, and due_or_context F1."""
    if not pred_actions and not gold_actions:
        return {
            "task_bound_owner_f1": 1.0,
            "matched_owner_acc": None,
            "due_context_f1": None,
        }
    if not pred_actions or not gold_actions:
        has_gold_due = any((a.due_or_context or "").strip() for a in gold_actions)
        return {
            "task_bound_owner_f1": 0.0,
            "matched_owner_acc": None,
            "due_context_f1": 0.0 if has_gold_due else None,
        }

    _, matches = hungarian_semantic_match(
        [a.task for a in pred_actions],
        [a.task for a in gold_actions],
        threshold=task_threshold,
        embed_fn=embed_fn,
    )
    if not matches:
        has_gold_due = any((a.due_or_context or "").strip() for a in gold_actions)
        return {
            "task_bound_owner_f1": 0.0,
            "matched_owner_acc": None,
            "due_context_f1": 0.0 if has_gold_due else None,
        }

    owner_hits = sum(
        1 for pi, gi, _ in matches if owner_matches(pred_actions[pi].owner, gold_actions[gi].owner)
    )
    prec = owner_hits / len(pred_actions)
    rec = owner_hits / len(gold_actions)
    owner_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    matched_owner_acc = owner_hits / len(matches)

    due_scores: List[float] = []
    for pi, gi, _ in matches:
        g_due = (gold_actions[gi].due_or_context or "").strip()
        p_due = (pred_actions[pi].due_or_context or "").strip()
        if not g_due and not p_due:
            continue
        if not g_due or not p_due:
            due_scores.append(0.0)
        else:
            sim_val = float(_sim_matrix([p_due], [g_due], embed_fn=embed_fn)[0, 0])
            due_scores.append(sim_val if sim_val >= due_threshold else 0.0)

    return {
        "task_bound_owner_f1": owner_f1,
        "matched_owner_acc": matched_owner_acc,
        "due_context_f1": float(np.mean(due_scores)) if due_scores else None,
    }


def evaluate_row(
    row_id: str,
    source: str,
    input_text: str,
    gold_json: str,
    pred_raw: str,
    embed_fn: Optional[EmbedFn] = None,
) -> Dict[str, object]:
    """Score a single prediction against its gold JSON."""
    gold, g_err = parse_strict_json(gold_json)
    if gold is None:
        raise ValueError(f"Invalid gold JSON on row {row_id}: {g_err}")

    is_zero_dec = len(gold.decisions) == 0
    is_zero_act = len(gold.action_items) == 0
    is_all_empty = is_zero_dec and is_zero_act and len(gold.open_questions) == 0

    pred, p_err = parse_strict_json(pred_raw)
    if pred is None:
        return {
            "id": row_id,
            "source": source,
            "is_synthetic": source in _SYNTHETIC_SOURCES,
            "json_valid": False,
            "parse_error": p_err,
            "is_zero_dec": is_zero_dec,
            "is_zero_act": is_zero_act,
            "is_all_empty": is_all_empty,
            "dec_restraint_ok": False,
            "act_restraint_ok": False,
            "full_restraint_ok": False,
            "dec_f1": 0.0,
            "act_f1": 0.0,
            "oq_f1": 0.0,
            "sem_f1": 0.0,
            "task_bound_owner_f1": 0.0,
            "matched_owner_acc": None,
            "due_context_f1": None,
            "quotes_total": 0,
            "quotes_grounded": 0,
        }

    dec_f1, _ = hungarian_semantic_match(
        [d.decision for d in pred.decisions],
        [d.decision for d in gold.decisions],
        threshold=0.45,
        embed_fn=embed_fn,
    )
    act_f1, _ = hungarian_semantic_match(
        [a.task for a in pred.action_items],
        [a.task for a in gold.action_items],
        threshold=0.45,
        embed_fn=embed_fn,
    )
    oq_f1, _ = hungarian_semantic_match(
        pred.open_questions,
        gold.open_questions,
        threshold=0.45,
        embed_fn=embed_fn,
    )

    owner_due = score_action_owners_and_due(
        pred.action_items,
        gold.action_items,
        embed_fn=embed_fn,
    )

    quotes_total = len(pred.decisions)
    quotes_grounded = sum(
        1
        for d in pred.decisions
        if find_grounded_quote(d.source_quote, input_text, min_ratio=1.0, min_jaccard=1.0) is not None
    )

    return {
        "id": row_id,
        "source": source,
        "is_synthetic": source in _SYNTHETIC_SOURCES,
        "json_valid": True,
        "parse_error": None,
        "is_zero_dec": is_zero_dec,
        "is_zero_act": is_zero_act,
        "is_all_empty": is_all_empty,
        "dec_restraint_ok": (len(pred.decisions) == 0) if is_zero_dec else True,
        "act_restraint_ok": (len(pred.action_items) == 0) if is_zero_act else True,
        "full_restraint_ok": (
            len(pred.decisions) == 0
            and len(pred.action_items) == 0
            and len(pred.open_questions) == 0
        )
        if is_all_empty
        else True,
        "dec_f1": dec_f1,
        "act_f1": act_f1,
        "oq_f1": oq_f1,
        "sem_f1": (dec_f1 + act_f1 + oq_f1) / 3.0,
        "task_bound_owner_f1": owner_due["task_bound_owner_f1"],
        "matched_owner_acc": owner_due["matched_owner_acc"],
        "due_context_f1": owner_due["due_context_f1"],
        "quotes_total": quotes_total,
        "quotes_grounded": quotes_grounded,
    }


def _pct(vals: Sequence[float]) -> Optional[float]:
    return round(100.0 * float(np.mean(vals)), 2) if vals else None


def summarize_rows(details: Sequence[Dict[str, object]]) -> Dict[str, Optional[float]]:
    """Aggregate row-level metrics into summary + composite quality."""
    if not details:
        raise ValueError("Cannot summarize empty details list")

    json_valid = _pct([1.0 if d["json_valid"] else 0.0 for d in details])
    q_tot = sum(int(d["quotes_total"]) for d in details)
    q_ok = sum(int(d["quotes_grounded"]) for d in details)
    quote_pct = round(100.0 * q_ok / q_tot, 2) if q_tot > 0 else 100.0

    dec_r = _pct([1.0 if d["dec_restraint_ok"] else 0.0 for d in details if d["is_zero_dec"]])
    act_r = _pct([1.0 if d["act_restraint_ok"] else 0.0 for d in details if d["is_zero_act"]])
    full_r = _pct([1.0 if d["full_restraint_ok"] else 0.0 for d in details if d["is_all_empty"]])

    pos_dec = _pct([float(d["dec_f1"]) for d in details if not d["is_zero_dec"]])
    pos_act = _pct([float(d["act_f1"]) for d in details if not d["is_zero_act"]])
    pos_oq = _pct([float(d["oq_f1"]) for d in details if not d["is_all_empty"]])
    pos_owner = _pct([float(d["task_bound_owner_f1"]) for d in details if not d["is_zero_act"]])
    matched_owner = _pct(
        [float(d["matched_owner_acc"]) for d in details if d["matched_owner_acc"] is not None]
    )
    due_f1 = _pct(
        [float(d["due_context_f1"]) for d in details if d["due_context_f1"] is not None]
    )

    ext_terms = [v for v in (pos_dec, pos_act, pos_oq, pos_owner) if v is not None]
    res_terms = [v for v in (dec_r, act_r, full_r) if v is not None]
    ext_mean = float(np.mean(ext_terms)) if ext_terms else 0.0
    res_mean = float(np.mean(res_terms)) if res_terms else 0.0
    composite = round(0.65 * ext_mean + 0.35 * res_mean, 2)

    return {
        "n_rows": len(details),
        "json_valid_pct": json_valid,
        "quote_grounded_pct": quote_pct,
        "restraint_pct": dec_r,
        "action_restraint_pct": act_r,
        "all_empty_restraint_pct": full_r,
        "pos_dec_f1_pct": pos_dec,
        "pos_act_f1_pct": pos_act,
        "pos_oq_f1_pct": pos_oq,
        "pos_owner_f1_pct": pos_owner,
        "matched_owner_acc_pct": matched_owner,
        "due_context_f1_pct": due_f1,
        "sem_f1_pct": _pct([float(d["sem_f1"]) for d in details]),
        "pos_sem_f1_pct": _pct([float(d["sem_f1"]) for d in details if not d["is_all_empty"]]),
        "composite_quality": composite,
    }


def split_real_vs_synthetic(details: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, Optional[float]]]:
    """Report real-source and synthetic-source metrics separately."""
    real = [d for d in details if not d["is_synthetic"]]
    syn = [d for d in details if d["is_synthetic"]]
    out: Dict[str, Dict[str, Optional[float]]] = {}
    if real:
        out["real"] = summarize_rows(real)
    if syn:
        out["synthetic"] = summarize_rows(syn)
    return out


def paired_bootstrap_delta(
    baseline_details: Sequence[Dict[str, object]],
    candidate_details: Sequence[Dict[str, object]],
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute paired bootstrap mean delta and 95% CI on composite_quality."""
    if len(baseline_details) != len(candidate_details):
        raise ValueError("Baseline and candidate detail lists must have equal length")

    n = len(baseline_details)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        b_sub = [baseline_details[i] for i in idx]
        c_sub = [candidate_details[i] for i in idx]
        deltas[b] = (
            float(summarize_rows(c_sub)["composite_quality"])
            - float(summarize_rows(b_sub)["composite_quality"])
        )

    observed = float(summarize_rows(candidate_details)["composite_quality"]) - float(
        summarize_rows(baseline_details)["composite_quality"]
    )
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return round(observed, 2), round(float(lo), 2), round(float(hi), 2)


def passes_promotion_gate(
    incumbent_summary: Dict[str, Optional[float]],
    candidate_summary: Dict[str, Optional[float]],
    boot_lo: float,
    max_restraint_drop: float = 2.0,
) -> Tuple[bool, List[str]]:
    """Strict promotion gate requiring boot_lo > 0 and floors on DecR, ActR, FullR, JSON, Quotes."""
    reasons: List[str] = []

    if boot_lo <= 0.0:
        reasons.append(f"bootstrap 95% CI lower bound ({boot_lo:+.2f}) does not exceed 0")

    if (candidate_summary.get("json_valid_pct") or 0.0) < 99.0:
        reasons.append("json_valid_pct below 99.0%")

    if (candidate_summary.get("quote_grounded_pct") or 0.0) < 98.0:
        reasons.append("quote_grounded_pct below 98.0%")

    for key, cap in (
        ("restraint_pct", 93.0),
        ("action_restraint_pct", 93.0),
        ("all_empty_restraint_pct", 80.0),
    ):
        inc = incumbent_summary.get(key)
        cand = candidate_summary.get(key)
        if inc is not None and cand is not None:
            floor = min(cap, inc - max_restraint_drop)
            if cand < floor:
                reasons.append(f"{key} regressed to {cand:.1f}% (floor {floor:.1f}%)")

    return len(reasons) == 0, reasons
