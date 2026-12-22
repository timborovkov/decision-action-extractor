"""Merge Stage 1 SFT LoRA into Qwen/Qwen3.5-4B, convert to GGUF, quantize to Q4_K_M, smoke-test, and upload."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from decision_extractor.schema import QWEN35_EOS_TOKEN_IDS, SYSTEM_PROMPT, parse_strict_json

GGUF_MODEL_CARD = """---
base_model: Qwen/Qwen3.5-4B
license: cc-by-nc-sa-4.0
language:
- en
pipeline_tag: text-generation
tags:
- gguf
- quantized
- qwen3_5
- llama.cpp
- ollama
- structured-output
- json-extraction
---

# Qwen3.5-4B Decision and Action Extractor (GGUF)

Quantized `Q4_K_M` GGUF build of the Stage 1 SFT checkpoint from [`timborovkov/qwen3.5-4b-decision-extractor`](https://huggingface.co/timborovkov/qwen3.5-4b-decision-extractor) (merged into [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B)).

- **Live CPU Demo Space:** [huggingface.co/spaces/timborovkov/decision-action-extractor](https://huggingface.co/spaces/timborovkov/decision-action-extractor)
- **LoRA Adapters (SFT + DPO):** [huggingface.co/timborovkov/qwen3.5-4b-decision-extractor](https://huggingface.co/timborovkov/qwen3.5-4b-decision-extractor)
- **Code, Chunker, Grounding Guards & Tests:** [github.com/timborovkov/decision-action-extractor](https://github.com/timborovkov/decision-action-extractor)

## Run locally with Ollama

```bash
ollama run hf.co/timborovkov/qwen3.5-4b-decision-extractor-GGUF:Q4_K_M
```

## Run locally with llama.cpp

Requires `llama.cpp` build `b9180+` with native `qwen35` support:

```bash
llama-server \\
  -hf timborovkov/qwen3.5-4b-decision-extractor-GGUF:Q4_K_M \\
  --ctx-size 2048 \\
  --port 8080
```

## Why Stage 1 SFT for the merged GGUF?

Stage 1 SFT holds `96.1%` dev action restraint and `94.4%` lockbox action restraint (compared to `84.4%` dev action restraint for Stage 2 DPO), making it the safer default for multi-chunk meetings and interactive CPU usage.

## License

`CC BY-NC-SA 4.0` (non-commercial, share-alike), matching the LoRA checkpoint license. See the [source model card](https://huggingface.co/timborovkov/qwen3.5-4b-decision-extractor) for full benchmark tables, real vs. synthetic breakdown, and caveats.
"""


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def merge_lora(base_id: str, adapter_id: str, revision: str, merged_dir: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    print(f"Loading base model {base_id} in bf16 on CPU...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(base_id)
    base_model = AutoModelForImageTextToText.from_pretrained(
        base_id,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )

    print(f"Loading LoRA adapter {adapter_id}@{revision}...", flush=True)
    peft_model = PeftModel.from_pretrained(base_model, adapter_id, revision=revision)
    print("Merging LoRA weights into base model...", flush=True)
    merged = peft_model.merge_and_unload()

    merged_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged model to {merged_dir}...", flush=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    gen_cfg = {
        "do_sample": False,
        "eos_token_id": list(QWEN35_EOS_TOKEN_IDS),
        "pad_token_id": QWEN35_EOS_TOKEN_IDS[-1],
        "max_new_tokens": 512,
    }
    (merged_dir / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2) + "\n")

    del merged, peft_model, base_model, tokenizer
    gc.collect()


def smoke_test_gguf(llama_cli: Path, gguf_path: Path, lib_dir: Path) -> None:
    sample_thread = (
        "[10:14] @maya: Quick Friday kudos, great launch everyone!\n"
        "[10:15] @dev: Should we move EU billing to Stripe or Adyen?\n"
        "[10:16] @maya: Let's stay on Stripe for Q3 and revisit in October.\n"
        "[10:17] @sam: Makes sense. I'll update the billing runbook by Wednesday."
    )
    prompt = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{sample_thread}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    prompt_file = gguf_path.parent / "smoke_prompt.txt"
    prompt_file.write_text(prompt, encoding="utf-8")

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"

    proc = subprocess.run(
        [
            str(llama_cli),
            "-m",
            str(gguf_path),
            "-f",
            str(prompt_file),
            "-n",
            "256",
            "--temp",
            "0",
            "--repeat-penalty",
            "1.08",
            "--no-display-prompt",
            "-r",
            "<|im_end|>",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    out = proc.stdout.strip()
    print("=== GGUF smoke test stdout ===")
    print(out)
    if proc.returncode != 0:
        print("=== GGUF smoke test stderr ===")
        print(proc.stderr[-2000:])
        raise RuntimeError(f"llama-cli exited with code {proc.returncode}")

    parsed, err = parse_strict_json(out)
    if parsed is None:
        raise RuntimeError(f"GGUF smoke test output failed strict JSON validation ({err}): {out}")
    print("GGUF smoke test PASSED strict JSON schema:", parsed.model_dump())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--adapter-repo", default="timborovkov/qwen3.5-4b-decision-extractor")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--target-gguf-repo", default="timborovkov/qwen3.5-4b-decision-extractor-GGUF")
    parser.add_argument("--quant", default="Q4_K_M")
    parser.add_argument("--llama-tag", default="b13604")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/gguf_work"))
    parser.add_argument("--skip-upload", action="store_true")
    args = parser.parse_args()

    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    merged_dir = work / "merged_hf"
    llama_repo = work / "llama.cpp"
    llama_bin_dir = work / "llama_bin"

    # 1. Merge LoRA into base model
    merge_lora(args.base_model, args.adapter_repo, args.revision, merged_dir)

    # 2. Fetch prebuilt llama.cpp binaries (llama-quantize + llama-cli) & shallow-clone convert script
    tar_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{args.llama_tag}/llama-{args.llama_tag}-bin-ubuntu-x64.tar.gz"
    tar_path = work / "llama-bin.tar.gz"
    print(f"Downloading {tar_url}...", flush=True)
    urllib.request.urlretrieve(tar_url, tar_path)
    llama_bin_dir.mkdir(parents=True, exist_ok=True)
    run_cmd(["tar", "-xzf", str(tar_path), "-C", str(llama_bin_dir)])
    tar_path.unlink(missing_ok=True)

    # Locate binaries inside extracted directory
    llama_quantize = next(llama_bin_dir.rglob("llama-quantize"))
    llama_cli = next(llama_bin_dir.rglob("llama-completion"), None) or next(llama_bin_dir.rglob("llama-cli"))
    lib_dir = llama_quantize.parent

    if not llama_repo.exists():
        run_cmd(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                args.llama_tag,
                "https://github.com/ggml-org/llama.cpp.git",
                str(llama_repo),
            ]
        )

    # Install gguf-py from llama.cpp checkout so convert_hf_to_gguf.py uses the matching version
    run_cmd([sys.executable, "-m", "pip", "install", "-q", str(llama_repo / "gguf-py"), "sentencepiece", "protobuf"])

    # 3. Convert merged HF model to bf16 GGUF, then delete merged HF weights to save disk
    bf16_gguf = work / "model-bf16.gguf"
    run_cmd(
        [
            sys.executable,
            str(llama_repo / "convert_hf_to_gguf.py"),
            str(merged_dir),
            "--outfile",
            str(bf16_gguf),
            "--outtype",
            "bf16",
        ]
    )
    shutil.rmtree(merged_dir, ignore_errors=True)

    # 4. Quantize bf16 GGUF -> Q4_K_M GGUF, then delete bf16 GGUF
    out_name = f"qwen3.5-4b-decision-extractor-sft-{args.quant}.gguf"
    quant_gguf = work / out_name
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    run_cmd([str(llama_quantize), str(bf16_gguf), str(quant_gguf), args.quant], env=env)
    bf16_gguf.unlink(missing_ok=True)
    print(f"Built {quant_gguf} ({quant_gguf.stat().st_size / 1e9:.2f} GB)", flush=True)

    # 5. Smoke-test quantized GGUF with strict JSON schema check
    smoke_test_gguf(llama_cli, quant_gguf, lib_dir)

    if args.skip_upload:
        return 0

    # 6. Upload GGUF + Model Card to Hugging Face
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=args.target_gguf_repo, repo_type="model", exist_ok=True)
    api.upload_file(
        repo_id=args.target_gguf_repo,
        path_or_fileobj=str(quant_gguf),
        path_in_repo=out_name,
        repo_type="model",
        commit_message=f"Upload merged Stage 1 SFT {args.quant} GGUF",
    )
    readme_path = work / "README.md"
    readme_path.write_text(GGUF_MODEL_CARD, encoding="utf-8")
    api.upload_file(
        repo_id=args.target_gguf_repo,
        path_or_fileobj=str(readme_path),
        path_in_repo="README.md",
        repo_type="model",
        commit_message="Add GGUF model card",
    )
    print(f"Published https://huggingface.co/{args.target_gguf_repo}/{out_name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
