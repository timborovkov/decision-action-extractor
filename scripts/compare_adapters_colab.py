"""Apples-to-apples evaluator comparing multiple LoRA checkpoints on one canonical scorer.

Use this on a Colab L4/A100 GPU to compare v10_backup, v11 SFT, and v11 DPO
under identical decoding (eos_token_id=[248046, 248044]) and the deduplicated
lockbox (excluding the 6 overlapping email threads).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from decision_extractor.inference import DecisionExtractor
from decision_extractor.scorer import (
    evaluate_row,
    paired_bootstrap_delta,
    passes_promotion_gate,
    split_real_vs_synthetic,
    summarize_rows,
)

DUPLICATE_LOCKBOX_IDS = {
    "lockbox_em_01",
    "lockbox_em_02",
    "lockbox_em_03",
    "lockbox_em_04",
    "lockbox_em_11",
    "lockbox_em_12",
}


def load_embedder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    return lambda texts: model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False)


def score_adapter(
    rows: List[Dict[str, str]],
    base_model: str,
    adapter_path: str | None,
    precision: str,
    embed_fn,
    use_pipeline: bool = False,
) -> List[Dict[str, object]]:
    extractor = DecisionExtractor(
        base_model_id=base_model,
        adapter_path=adapter_path,
        precision=precision,
    )
    details = []
    for row in rows:
        if use_pipeline:
            pred_raw = extractor.extract(row["input_text"]).result.model_dump_json()
        else:
            pred_raw = extractor._generate_batch([row["input_text"]], max_new_tokens=512)[0]
        details.append(
            evaluate_row(
                row_id=row["id"],
                source=row["source"],
                input_text=row["input_text"],
                gold_json=row["target_json"],
                pred_raw=pred_raw,
                embed_fn=embed_fn,
            )
        )
    return details


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True, help="Path to approved eval JSON/JSONL.")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--adapters", nargs="+", required=True, help="name=path pairs (use 'none' for base).")
    parser.add_argument("--precision", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--use-pipeline", action="store_true", help="Evaluate full chunk+guard+dedup pipeline.")
    parser.add_argument("--exclude-dup-lockbox", action="store_true", default=True)
    parser.add_argument("--out", type=Path, default=Path("eval_comparison.json"))
    args = parser.parse_args()

    raw_text = args.dataset.read_text(encoding="utf-8").strip()
    if raw_text.startswith("["):
        all_rows = json.loads(raw_text)
    else:
        all_rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

    eval_rows = [
        r
        for r in all_rows
        if r.get("status", "approved") == "approved"
        and r.get("split") == "eval"
        and (not args.exclude_dup_lockbox or r["id"] not in DUPLICATE_LOCKBOX_IDS)
    ]

    embed_fn = load_embedder()
    results = {}
    raw_details = {}
    for spec in args.adapters:
        name, path = spec.split("=", 1)
        adapter_path = None if path.lower() == "none" else path
        details = score_adapter(
            eval_rows,
            base_model=args.base_model,
            adapter_path=adapter_path,
            precision=args.precision,
            embed_fn=embed_fn,
            use_pipeline=args.use_pipeline,
        )
        raw_details[name] = details
        results[name] = {
            "overall": summarize_rows(details),
            "by_origin": split_real_vs_synthetic(details),
        }
        print(f"[{name}] overall={results[name]['overall']}")

    names = list(raw_details.keys())
    if len(names) >= 2:
        base_name = names[0]
        for cand in names[1:]:
            delta, lo, hi = paired_bootstrap_delta(raw_details[base_name], raw_details[cand])
            ok, reasons = passes_promotion_gate(
                results[base_name]["overall"],
                results[cand]["overall"],
                boot_lo=lo,
            )
            print(f"Bootstrap {cand} vs {base_name}: {delta:+.2f} (95% CI [{lo:+.2f}, {hi:+.2f}]) | gate={ok} {reasons}")

    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
