"""Unit tests covering every P0 fix and repository hygiene invariant."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from decision_extractor.chunker import chunk_transcript, extract_speaker_prefix
from decision_extractor.cli import package_adapter_dir
from decision_extractor.dedup import merge_chunk_extractions, owners_compatible
from decision_extractor.grounding import (
    find_grounded_quote,
    ground_action_owners,
    ground_decisions,
    owner_is_grounded,
)
from decision_extractor.inference import build_generation_kwargs
from decision_extractor.schema import (
    QWEN35_EOS_TOKEN_IDS,
    ActionItem,
    DecisionItem,
    ExtractionResult,
    parse_strict_json,
)
from decision_extractor.scorer import (
    evaluate_row,
    hungarian_semantic_match,
    owner_matches,
    paired_bootstrap_delta,
    passes_promotion_gate,
    score_action_owners_and_due,
    split_real_vs_synthetic,
    summarize_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_strict_schema_rejects_missing_or_extra_keys():
    parsed, err = parse_strict_json("{}")
    assert parsed is None and err is not None

    parsed, err = parse_strict_json(
        '{"decisions": [], "action_items": [], "open_questions": [], "extra": 1}'
    )
    assert parsed is None and err is not None

    parsed, err = parse_strict_json(
        '{"decisions": [], "action_items": [], "open_questions": []}'
    )
    assert err is None and parsed is not None


def test_chunker_preserves_timestamped_speaker_prefix():
    assert extract_speaker_prefix("[09:12] Lena: hello") == "[09:12] Lena: "
    assert extract_speaker_prefix("[17:04] #recruiting @kendra-rec: hi") == "[17:04] #recruiting @kendra-rec: "
    assert extract_speaker_prefix("10:15 AM Alice Smith: hello") == "10:15 AM Alice Smith: "
    assert extract_speaker_prefix("Speaker 1: hello") == "Speaker 1: "

    long_turn = "[09:12] Lena: " + "We need to finish the migration checklist before Friday. " * 25
    chunks = chunk_transcript(long_turn, max_chars=400, overlap_chars=60)
    assert len(chunks) >= 3
    for ch in chunks:
        for line in ch.splitlines():
            assert line.startswith("[09:12] Lena: "), f"Lost speaker prefix on line: {line[:40]}"


def test_chunker_never_drops_words_or_duplicates_tail():
    lines = [f"[10:{i:02d}] Speaker {i % 3}: Point number {i} is logged here for tracking." for i in range(60)]
    text = "\n".join(lines)
    chunks = chunk_transcript(text, max_chars=500, overlap_chars=120)
    assert len(chunks) > 2
    assert chunks[-1] != chunks[-2]
    joined = "\n".join(chunks)
    for i in range(60):
        assert f"Point number {i}" in joined


def test_quote_grounding_rejects_negation_flip_and_ship_skip():
    source = "Maya: We will not launch the billing migration on Monday until QA signs off."
    assert find_grounded_quote("We will launch the billing migration on Monday", source) is None

    source_skip = "Dev: Let's skip the release today."
    assert find_grounded_quote("Let's ship the release today.", source_skip) is None

    # Exact verbatim quote succeeds.
    ok = find_grounded_quote("We will not launch the billing migration on Monday", source)
    assert ok == "We will not launch the billing migration on Monday"


def test_owner_grounding_guard_catches_hallucinated_name():
    chunk = "[10:15] Maya: Sam will update the billing runbook by Wednesday."
    assert owner_is_grounded("Sam", chunk) is True
    assert owner_is_grounded("Unassigned", chunk) is True
    assert owner_is_grounded("Elizabeth Sager", chunk) is False

    items = [
        ActionItem(task="Update billing runbook", owner="Sam", due_or_context="By Wednesday"),
        ActionItem(task="Review contract", owner="Elizabeth Sager", due_or_context=""),
    ]
    grounded, reassigned = ground_action_owners(items, chunk)
    assert grounded[0].owner == "Sam"
    assert grounded[1].owner == "Unassigned"
    assert reassigned == [("Review contract", "Elizabeth Sager")]


def test_merge_never_collapses_same_chunk_or_different_decisions_with_shared_quote():
    # Exact Opus 5.6 counterexample: two distinct bills sharing "Motion carries, 13 ayes."
    bill_803 = DecisionItem(decision="Council Bill 803 passed.", source_quote="Motion carries, 13 ayes.")
    bill_811 = DecisionItem(decision="Council Bill 811 postponed.", source_quote="Motion carries, 13 ayes.")

    # Same chunk: both MUST survive.
    same_chunk = merge_chunk_extractions(
        [ExtractionResult(decisions=[bill_803, bill_811], action_items=[], open_questions=[])]
    )
    assert len(same_chunk.decisions) == 2

    # Adjacent chunks: distinct decisions sharing boilerplate quote MUST both survive.
    adj_chunks = merge_chunk_extractions(
        [
            ExtractionResult(decisions=[bill_803], action_items=[], open_questions=[]),
            ExtractionResult(decisions=[bill_811], action_items=[], open_questions=[]),
        ]
    )
    assert len(adj_chunks.decisions) == 2

    # True duplicate across adjacent chunks DOES merge.
    dup_chunks = merge_chunk_extractions(
        [
            ExtractionResult(
                decisions=[DecisionItem(decision="Stay on Stripe for Q3.", source_quote="Let's stay on Stripe for Q3.")],
                action_items=[],
                open_questions=[],
            ),
            ExtractionResult(
                decisions=[DecisionItem(decision="Stay on Stripe for Q3 billing.", source_quote="Let's stay on Stripe for Q3.")],
                action_items=[],
                open_questions=[],
            ),
        ]
    )
    assert len(dup_chunks.decisions) == 1


def test_owner_word_boundary_rejects_substring_collision():
    assert owner_matches("Al", "Alice") is False
    assert owners_compatible("Al", "Alice") is False
    assert owner_matches("Alice", "Alice Smith") is True
    assert owners_compatible("Alice", "Alice Smith") is True
    assert owner_matches("@maya", "Maya") is True


def test_generation_kwargs_always_include_qwen35_eos():
    kw = build_generation_kwargs(prompt_len=128, max_new_tokens=512)
    assert kw["eos_token_id"] == QWEN35_EOS_TOKEN_IDS
    assert kw["eos_token_id"] == [248046, 248044]
    assert kw["do_sample"] is False


def test_scorer_decouples_matched_owner_and_scores_due_context():
    preds = [ActionItem(task="Update billing runbook", owner="Sam", due_or_context="By Wednesday")]
    golds = [
        ActionItem(task="Update billing runbook", owner="Sam", due_or_context="By Wednesday"),
        ActionItem(task="Audit database shards", owner="Maya", due_or_context="Friday"),
    ]
    res = score_action_owners_and_due(preds, golds)
    # Only 1 of 2 gold tasks matched, so task-bound F1 < 1.0, while matched-pair owner acc == 1.0.
    assert res["matched_owner_acc"] == pytest.approx(1.0)
    assert res["task_bound_owner_f1"] < 1.0
    assert res["due_context_f1"] == pytest.approx(1.0)


def test_promotion_gate_rejects_actr_regression_and_zero_crossing_ci():
    incumbent = {
        "json_valid_pct": 100.0,
        "quote_grounded_pct": 99.2,
        "restraint_pct": 91.2,
        "action_restraint_pct": 96.1,
        "all_empty_restraint_pct": 82.2,
    }
    dpo_cand = {
        "json_valid_pct": 100.0,
        "quote_grounded_pct": 100.0,
        "restraint_pct": 100.0,
        "action_restraint_pct": 84.4,
        "all_empty_restraint_pct": 82.2,
    }
    ok, reasons = passes_promotion_gate(incumbent, dpo_cand, boot_lo=-1.53)
    assert ok is False
    assert any("lower bound" in r for r in reasons)
    assert any("action_restraint_pct" in r for r in reasons)


def test_package_adapter_strips_ref_and_writes_generation_config(tmp_path: Path):
    src = tmp_path / "raw_adapter"
    (src / "ref").mkdir(parents=True)
    (src / "ref" / "adapter_model.safetensors").write_bytes(b"stale_ref")
    (src / "adapter_config.json").write_text('{"r": 32}')
    (src / "adapter_model.safetensors").write_bytes(b"weights")

    dst = tmp_path / "clean_adapter"
    package_adapter_dir(src, dst)

    assert not (dst / "ref").exists()
    assert (dst / "adapter_config.json").is_file()
    assert (dst / "adapter_model.safetensors").is_file()
    gen_cfg = json.loads((dst / "generation_config.json").read_text())
    assert gen_cfg["eos_token_id"] == [248046, 248044]


def test_repo_hygiene_no_sheet_id_no_private_email_no_nc_datasets():
    forbidden = [
        "1rHVWlq1jmj1K66YnZ_67UhaDaVpCUsVlEZhAuw3tDfo",
        "dragental@gmail.com",
    ]
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in {".git", ".venv", "__pycache__", "hf_release", "assets"} for part in path.parts):
            continue
        if path.suffix in {".jpg", ".png", ".safetensors"}:
            continue
        if path.name == "test_extractor.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for token in forbidden:
            assert token not in text, f"Found forbidden token {token} in {path}"

    # Verify synthetic_dataset.jsonl contains ONLY work_chat and ood_stress rows.
    syn_path = REPO_ROOT / "data" / "synthetic_dataset.jsonl"
    assert syn_path.is_file()
    lines = syn_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 343
    for line in lines:
        row = json.loads(line)
        assert row["source"] in {"work_chat", "ood_stress"}
        assert row["synthetic"] is True


def test_system_prompt_matches_exact_training_hash():
    import hashlib
    from decision_extractor.schema import SYSTEM_PROMPT

    assert hashlib.md5(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:8] == "e95b6e11"


def test_colab_demo_notebook_compiles_cleanly():
    import ast

    nb_path = REPO_ROOT / "notebooks" / "decision_action_extractor.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 5
    full_src = []
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        # Strip Colab `!pip` magic line before AST parse.
        py_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith("!")]
        ast.parse("\n".join(py_lines), filename=f"cell_{idx}")
        full_src.append(src)
    joined = "\n".join(full_src)
    assert "timborovkov/qwen3.5-4b-decision-extractor" in joined
    assert "DecisionExtractor" in joined
    assert "drive.mount" not in joined
    assert "#egg=" not in joined
    assert "check=True" in joined

