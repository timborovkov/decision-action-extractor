"""Command-line entrypoints for extraction and clean Hugging Face adapter packaging."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .schema import QWEN35_EOS_TOKEN_IDS


def package_adapter_dir(source_dir: Path, output_dir: Path) -> None:
    """Copy a trained LoRA adapter cleanly for Hugging Face release.

    - Excludes any accidental TRL `ref/` reference-adapter subfolder.
    - Writes `generation_config.json` with explicit Qwen3.5 EOS token IDs.
    """
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {source_dir}")
    if not (source_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {source_dir}")
    if not (source_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {source_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for item in source_dir.iterdir():
        if item.name == "ref":
            continue
        dest = output_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dest)

    gen_cfg = {
        "do_sample": False,
        "eos_token_id": list(QWEN35_EOS_TOKEN_IDS),
        "pad_token_id": QWEN35_EOS_TOKEN_IDS[-1],
        "max_new_tokens": 512,
    }
    (output_dir / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="decision-extract",
        description="Extract grounded decisions, action items, and open questions from text.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run extraction on a text file or stdin.")
    run_p.add_argument("--input", "-i", type=Path, help="Input transcript file (reads stdin if omitted).")
    run_p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    run_p.add_argument("--adapter", default=None, help="Local path or Hugging Face repo ID for LoRA adapter.")
    run_p.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    run_p.add_argument("--max-chars", type=int, default=2200)
    run_p.add_argument("--overlap-chars", type=int, default=300)
    run_p.add_argument("--batch-size", type=int, default=8)
    run_p.add_argument("--no-owner-guard", action="store_true")

    pkg_p = sub.add_parser("package-adapter", help="Clean a LoRA directory and add generation_config.json.")
    pkg_p.add_argument("source_dir", type=Path)
    pkg_p.add_argument("output_dir", type=Path)

    args = parser.parse_args(argv)

    if args.command == "package-adapter":
        package_adapter_dir(args.source_dir, args.output_dir)
        print(f"Packaged clean adapter to {args.output_dir}")
        return 0

    from .inference import DecisionExtractor

    text = args.input.read_text(encoding="utf-8") if args.input else sys.stdin.read()
    extractor = DecisionExtractor(
        base_model_id=args.base_model,
        adapter_path=args.adapter,
        precision=args.precision,
    )
    report = extractor.extract(
        text,
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
        batch_size=args.batch_size,
        enable_owner_guard=not args.no_owner_guard,
    )
    print(report.result.model_dump_json(indent=2))
    if report.warnings:
        for w in report.warnings:
            print(f"[warning] {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
