# Decision and action extractor

[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-qwen3.5--4b--decision--extractor-FFD21E?logo=huggingface)](https://huggingface.co/timborovkov/qwen3.5-4b-decision-extractor)
[![GGUF Weights](https://img.shields.io/badge/GGUF-Q4__K__M%20%7C%20Ollama-green)](https://huggingface.co/timborovkov/qwen3.5-4b-decision-extractor-GGUF)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timborovkov/decision-action-extractor/blob/main/notebooks/decision_action_extractor.ipynb)

Fine-tuned `Qwen/Qwen3.5-4B` LoRA adapters and a grounded extraction pipeline that turn messy group chats, email threads, and meeting transcripts into strict JSON with verbatim decision quotes, action item owners, and open questions.

![What it does: messy thread to strict grounded JSON](docs/assets/what_it_does.jpg)

## What this project includes

- **Python package (`src/decision_extractor`)** with a strict Pydantic schema, turn-aware overlapping chunker, verbatim quote and negation guard, owner-grounding guard, adjacent-chunk deduplicator, batched inference with truncation retry, and a single canonical evaluator.
- **Two `bf16` LoRA adapters on Hugging Face** (`r=32`, base `Qwen/Qwen3.5-4B`): Stage 1 SFT (`main`, recommended for multi-chunk transcripts) and Stage 2 on-policy DPO (`revision="dpo"`, tuned for short single-chunk threads).
- **Cleaned Colab notebooks (`notebooks/`)** for fine-tuning, OpenRouter few-shot benchmarking, and interactive Gradio demos.
- **License-safe synthetic dataset (`data/synthetic_dataset.jsonl`)** with all 343 approved synthetic `work_chat` and `ood_stress` rows, plus the full run history in [`eval/eval_results.tsv`](eval/eval_results.tsv).

## How it works

![How it works: inference pipeline and two-stage training](docs/assets/how_it_works.jpg)

1. `chunk_transcript` splits long inputs into overlapping 2,200-character turns while preserving timestamped speaker prefixes such as `[09:12] Lena:`.
2. `DecisionExtractor` runs batched greedy generation on `Qwen/Qwen3.5-4B` plus the LoRA adapter, setting `eos_token_id=[248046, 248044]` explicitly so generation stops at `<|im_end|>` and applying `OutputOnlyRepetitionPenaltyLogitsProcessor` only to generated tokens.
3. `parse_strict_json` validates the output against `ExtractionResult` (`extra="forbid"`, no default empty lists) and retries truncated chunks once at 768 tokens.
4. `ground_decisions` verifies or snaps every `source_quote` verbatim against the chunk while rejecting negation flips, and `ground_action_owners` downgrades hallucinated owners not present in the chunk to `"Unassigned"`.
5. `merge_chunk_extractions` merges duplicate items only across adjacent chunks and requires both decision-text similarity and quote similarity so distinct decisions sharing boilerplate votes never collapse.

See [`docs/methodology.md`](docs/methodology.md) for the full training recipe, scoring formula, and design notes.

## Benchmark summary

![Qwen3.5-4B fine-tuned vs 6-shot DeepSeek V4.1 Flash](docs/assets/benchmark_honest.jpg)

Every run below was scored with strict 1-to-1 item matching (0.45 similarity floor), task-bound owner matching, strict schema validation, and an always-empty baseline floor of `35.0` composite quality. DeepSeek V4.1 Flash received 6 balanced training examples in its prompt (5.5x more input tokens than the 0-shot 4B prompt).

| Model | Split | JSON valid | Raw quotes | Dec restraint | Act restraint | Full silence | Pos owner | Composite |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Always-empty baseline | Dev (160) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 35.00 |
| Base `Qwen/Qwen3.5-4B` (`bf16`) | Dev (160) | 98.1% | 97.2% | 73.5% | 63.6% | 33.3% | 58.7% | 58.69 |
| DeepSeek V4.1 Flash (0-shot) | Dev (160) | 100.0% | 99.0% | 64.7% | N/A | 37.8% | 72.9% | 67.15 |
| DeepSeek V4.1 Flash (6-shot) | Dev (160) | 100.0% | 99.2% | 88.2% | N/A | 71.1% | **74.8%** | 76.48 |
| Tuned 4B, Stage 1 SFT (0-shot) | Dev (160) | **100.0%** | 99.2% | 91.2% | **96.1%** | **82.2%** | 63.2% | 75.84 |
| Tuned 4B, Stage 2 DPO (0-shot) | Dev (160) | **100.0%** | **100.0%** | **100.0%** | 84.4% | **82.2%** | 68.0% | **76.91** |
| Base `Qwen/Qwen3.5-4B` (`bf16`) | Lockbox (60) | 98.3% | 97.9% | 80.0% | 61.1% | 22.7% | 46.1% | 46.38 |
| DeepSeek V4.1 Flash (0-shot) | Lockbox (60) | 100.0% | 96.0% | 86.7% | N/A | 27.3% | **69.4%** | 62.69 |
| DeepSeek V4.1 Flash (6-shot) | Lockbox (60) | 100.0% | **100.0%** | 96.7% | N/A | 63.6% | 63.1% | 66.11 |
| Tuned 4B, Stage 1 SFT (0-shot) | Lockbox (60) | **100.0%** | **100.0%** | **100.0%** | **94.4%** | 63.6% | 51.1% | 64.14 |
| Tuned 4B, Stage 2 DPO (0-shot) | Lockbox (60) | **100.0%** | **100.0%** | **100.0%** | 91.7% | **72.7%** | 64.3% | **67.70** |

### Choosing between SFT and DPO

- **Use Stage 1 SFT (`main`) for long, multi-chunk transcripts.** Action restraint is `96.1%` on dev and `94.4%` on lockbox, and dev decision F1 is `74.8` vs `70.3` for DPO. Across 10 empty chunks, higher per-chunk action restraint avoids compounding false action items.
- **Use Stage 2 DPO (`revision="dpo"`) for short, single-chunk threads where decision silence matters most.** Decision restraint reaches `100.0%` across all 98 zero-decision rows and action recall rises (`73.2` dev, `65.5` lockbox), at the cost of lower dev action restraint (`84.4%`).

### Honest caveats and known limitations

- **Composite parity, not a proven win over DeepSeek 6-shot.** The `+0.43` dev margin and `+1.59` lockbox margin sit within sampling noise. On dev, 6-shot DeepSeek leads raw extraction (`Dec 73.4 vs 70.3`, `Act 75.5 vs 73.2`, `PosOwner 74.8 vs 68.0`), while the tuned 4B model leads silence (`DecR` and `FullR`).
- **DPO over SFT is a trade-off, not a statistically significant composite gain.** The paired bootstrap 95% confidence interval on dev composite delta is `[-1.53, +3.64]`.
- **Real vs. synthetic gap.** On dev, synthetic chats (`work_chat` and `ood_stress`, 41% of dev) score `93.5%` on `PosOwner` and `89.7%` on `PosSemF1`, while real public sources (`qmsum`, `meetingbank`, `dialogsum`, `email_thread`) score `36.3%` on `PosOwner` and `69.5%` on `PosSemF1`.
- **Lockbox history.** The 60-row lockbox was evaluated across multiple iterations and contains 6 Enron email threads that overlap dev threads (`lockbox_em_01`, `02`, `03`, `04`, `11`, `12`). Use [`scripts/compare_adapters_colab.py`](scripts/compare_adapters_colab.py) to score deduplicated splits and compare checkpoints apples-to-apples.
- **Precision.** Benchmarks ran in `bf16` on an NVIDIA L4 GPU (`2.0s/row`). `fp16` on T4 is supported but has not been benchmarked against `bf16`.

## Quickstart

Launch the [1-click Colab Gradio demo](https://colab.research.google.com/github/timborovkov/decision-action-extractor/blob/main/notebooks/decision_action_extractor.ipynb) (runs automatic Base vs. Fine-Tuned smoke tests and opens an interactive UI on a free T4 or L4 GPU), or run the merged `Q4_K_M` GGUF locally with Ollama using [`Modelfile`](Modelfile) (which bakes in the exact `e95b6e11` system prompt and stop tokens):

```bash
ollama create decision-extractor -f Modelfile
ollama run decision-extractor
```

Paste any raw chat log, email thread, or meeting transcript directly as the user message. See [`MODEL_CARD.md`](MODEL_CARD.md#how-to-prompt-this-model) for the exact system prompt and decoding settings.

Install the package and inference dependencies:

```bash
pip install -e ".[inference]"
```

Run extraction from the command line:

```bash
decision-extract run \
  --input sample.txt \
  --adapter timborovkov/qwen3.5-4b-decision-extractor \
  --precision bf16
```

Run extraction from Python (always pass `eos_token_id=[248046, 248044]` if calling `transformers` directly):

```python
from decision_extractor.inference import DecisionExtractor

extractor = DecisionExtractor(
    base_model_id="Qwen/Qwen3.5-4B",
    adapter_path="timborovkov/qwen3.5-4b-decision-extractor",
    precision="bf16",
)
report = extractor.extract(transcript_text)
print(report.result.model_dump_json(indent=2))
```

Launch the local Gradio UI:

```bash
pip install -e ".[inference,demo]"
python scripts/app.py --adapter timborovkov/qwen3.5-4b-decision-extractor
```

Run the unit test suite (requires no GPU):

```bash
uv run --with pytest --with pydantic --with scipy --with numpy pytest
```

## Repository layout

- `src/decision_extractor/` holds the schema, chunker, grounding guards, deduplicator, inference runtime, canonical scorer, and CLI.
- `tests/test_extractor.py` verifies chunking, negation guards, owner guards, cross-chunk merging, promotion gates, and repo hygiene.
- `notebooks/` holds cleaned Colab notebooks with outputs and private sheet IDs stripped.
- `scripts/` holds the Gradio demo (`app.py`), apples-to-apples adapter evaluator (`compare_adapters_colab.py`), and Hugging Face publisher (`upload_to_hf.py`).
- `data/synthetic_dataset.jsonl` holds the 343 license-safe synthetic rows (`work_chat` and `ood_stress`).
- `eval/eval_results.tsv` holds the logged evaluation scoreboard.
- `MODEL_CARD.md` holds the Hugging Face model card.

## Licensing

- **Code in this repository:** Apache-2.0 (see [`LICENSE`](LICENSE)).
- **Base model (`Qwen/Qwen3.5-4B`):** Apache-2.0.
- **Trained LoRA weights on Hugging Face:** `CC BY-NC-SA 4.0` (non-commercial, share-alike), because the training mixture included DialogSum (`CC BY-NC-SA 4.0`) and MeetingBank. Commercial deployments must retrain on commercial-clean data only.
- **Excluded data:** Raw Enron email text (PII), DialogSum, MeetingBank, and SAMSum text are not included in this repository.
