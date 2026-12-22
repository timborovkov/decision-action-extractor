"""Upload cleaned SFT and DPO LoRA adapters + Model Card to Hugging Face Hub.

Usage:
    export HF_TOKEN=hf_...
    python scripts/upload_to_hf.py \
        --repo-id timborovkov/qwen3.5-4b-decision-extractor \
        --sft-dir hf_release/sft \
        --dpo-dir hf_release/dpo \
        --model-card MODEL_CARD.md
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True, help="Target HF repo, e.g. user/qwen3.5-4b-decision-extractor")
    parser.add_argument("--sft-dir", type=Path, required=True, help="Cleaned Stage 1 SFT adapter directory")
    parser.add_argument("--dpo-dir", type=Path, default=None, help="Optional cleaned Stage 2 DPO adapter directory")
    parser.add_argument("--model-card", type=Path, default=Path("MODEL_CARD.md"))
    parser.add_argument("--assets-dir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--default-variant", choices=["sft", "dpo"], default="sft")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True, private=args.private)

    def upload_card_and_assets(revision: str) -> None:
        api.upload_file(
            repo_id=args.repo_id,
            path_or_fileobj=str(args.model_card),
            path_in_repo="README.md",
            repo_type="model",
            revision=revision,
            commit_message=f"Update Hugging Face model card on {revision}",
        )
        if args.assets_dir and args.assets_dir.is_dir():
            api.upload_folder(
                repo_id=args.repo_id,
                folder_path=str(args.assets_dir),
                path_in_repo="assets",
                repo_type="model",
                revision=revision,
                commit_message=f"Upload visual explainers to assets/ on {revision}",
            )

    # Publish the recommended default checkpoint on `main` (Stage 1 SFT by default
    # for safer multi-chunk action restraint).
    main_dir = args.sft_dir if args.default_variant == "sft" else args.dpo_dir
    if main_dir is None:
        raise ValueError("Selected default variant directory was not provided.")

    api.upload_folder(
        repo_id=args.repo_id,
        folder_path=str(main_dir),
        repo_type="model",
        revision="main",
        ignore_patterns=["ref/*", "ref", "README.md"],
        commit_message=f"Upload cleaned Qwen3.5-4B LoRA ({args.default_variant} default)",
    )
    upload_card_and_assets("main")

    # Upload the alternate variant to its own named branch so users can select via `revision=`.
    if args.dpo_dir is not None:
        alt_branch = "dpo" if args.default_variant == "sft" else "sft"
        alt_dir = args.dpo_dir if args.default_variant == "sft" else args.sft_dir
        api.create_branch(repo_id=args.repo_id, branch=alt_branch, repo_type="model", exist_ok=True)
        api.upload_folder(
            repo_id=args.repo_id,
            folder_path=str(alt_dir),
            repo_type="model",
            revision=alt_branch,
            ignore_patterns=["ref/*", "ref", "README.md"],
            commit_message=f"Upload cleaned Qwen3.5-4B LoRA ({alt_branch} variant)",
        )
        upload_card_and_assets(alt_branch)

    print(f"Published https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
