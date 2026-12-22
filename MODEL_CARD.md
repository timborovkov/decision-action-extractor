---
base_model: Qwen/Qwen3.5-4B
library_name: peft
license: cc-by-nc-sa-4.0
language:
- en
pipeline_tag: text-generation
tags:
- lora
- qwen3_5
- structured-output
- json-extraction
- meeting-summarization
- dpo
- sft
---

# Qwen3.5-4B Decision and Action Extractor (LoRA)

[![GGUF Weights](https://img.shields.io/badge/GGUF-Q4__K__M%20%7C%20Ollama-green)](https://huggingface.co/timborovkov/qwen3.5-4b-decision-extractor-GGUF)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timborovkov/decision-action-extractor/blob/main/notebooks/decision_action_extractor.ipynb)
[![GitHub Repo](https://img.shields.io/badge/GitHub-decision--action--extractor-181717?logo=github)](https://github.com/timborovkov/decision-action-extractor)

LoRA adapters (`r=32`, `bf16`) for [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) that extract structured decisions with verbatim `source_quote` spans, action items with canonical owners, and open questions from chats, emails, and meeting transcripts.

![What it does: messy thread to strict grounded JSON](assets/what_it_does.jpg)

## Choose a revision

- **Default branch (`main`):** Stage 1 SFT adapter (`96.1%` dev action restraint, `94.4%` lockbox action restraint, `74.8` dev decision F1). Recommended for long multi-chunk transcripts.
- **Alternate branch (`revision="dpo"`):** Stage 2 on-policy DPO adapter (`100.0%` decision restraint across all 98 zero-decision rows, higher action recall, `84.4%` dev action restraint). Better suited for short single-chunk threads.

## Try it interactively

- **Run locally in 1 command with Ollama (`Q4_K_M` GGUF, ~2.6 GB):**
  ```bash
  ollama run hf.co/timborovkov/qwen3.5-4b-decision-extractor-GGUF:Q4_K_M
  ```
- **1-click interactive Gradio demo in Google Colab (Base vs. Fine-Tuned SFT/DPO side by side):**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timborovkov/decision-action-extractor/blob/main/notebooks/decision_action_extractor.ipynb)

## How it works

![How it works: inference pipeline and two-stage training](assets/how_it_works.jpg)

The production chunker, negation-checked quote guard, owner-grounding guard, and adjacent-chunk deduplicator live in the companion Python package at [github.com/timborovkov/decision-action-extractor](https://github.com/timborovkov/decision-action-extractor).

## Quickstart

Always pass `eos_token_id=[248046, 248044]` when calling `model.generate()`. The base `Qwen/Qwen3.5-4B` config defaults EOS to `<|endoftext|>` (`248044`) rather than `<|im_end|>` (`248046`).

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

base_id = "Qwen/Qwen3.5-4B"
adapter_id = "timborovkov/qwen3.5-4b-decision-extractor"  # add revision="dpo" for Stage 2 DPO

processor = AutoProcessor.from_pretrained(base_id)
tokenizer = processor.tokenizer
base_model = AutoModelForImageTextToText.from_pretrained(
    base_id, dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base_model, adapter_id).eval()

system_prompt = """You extract structured decisions, action items, and open questions from a conversation, email thread, or meeting transcript.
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

thread = """[10:14] @maya: Quick Friday kudos, great launch everyone!
[10:15] @dev: Should we move EU billing to Stripe or Adyen?
[10:16] @maya: Let's stay on Stripe for Q3 and revisit in October.
[10:17] @sam: Makes sense. I'll update the billing runbook by Wednesday."""

prompt = tokenizer.apply_chat_template(
    [{"role": "system", "content": system_prompt}, {"role": "user", "content": thread}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.inference_mode():
    out = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False,
        eos_token_id=[248046, 248044],
        pad_token_id=248044,
    )

print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Evaluation summary

![Qwen3.5-4B fine-tuned vs 6-shot DeepSeek V4.1 Flash](assets/benchmark_honest.jpg)

Scored in `bf16` on one NVIDIA L4 GPU (`2.0s/row`) with strict Pydantic validation (`extra="forbid"`), optimal 1-to-1 item matching (`0.45` floor on `all-MiniLM-L6-v2`), task-bound owner matching (`0.72` floor), and an always-empty baseline floor of `35.0`.

| Model | Split | JSON | Raw quotes | DecR | ActR | FullR | PosOwner | Composite |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen/Qwen3.5-4B` | Dev (160) | 98.1% | 97.2% | 73.5% | 63.6% | 33.3% | 58.7% | 58.69 |
| DeepSeek V4.1 Flash (6-shot, 5.5x tokens) | Dev (160) | 100.0% | 99.2% | 88.2% | N/A | 71.1% | 74.8% | 76.48 |
| Stage 1 SFT (`main`) | Dev (160) | 100.0% | 99.2% | 91.2% | 96.1% | 82.2% | 63.2% | 75.84 |
| Stage 2 DPO (`dpo`) | Dev (160) | 100.0% | 100.0% | 100.0% | 84.4% | 82.2% | 68.0% | 76.91 |
| Base `Qwen/Qwen3.5-4B` | Lockbox (60) | 98.3% | 97.9% | 80.0% | 61.1% | 22.7% | 46.1% | 46.38 |
| DeepSeek V4.1 Flash (6-shot) | Lockbox (60) | 100.0% | 100.0% | 96.7% | N/A | 63.6% | 63.1% | 66.11 |
| Stage 1 SFT (`main`) | Lockbox (60) | 100.0% | 100.0% | 100.0% | 94.4% | 63.6% | 51.1% | 64.14 |
| Stage 2 DPO (`dpo`) | Lockbox (60) | 100.0% | 100.0% | 100.0% | 91.7% | 72.7% | 64.3% | 67.70 |

## Training recipe

- **Base model:** `Qwen/Qwen3.5-4B` (`bf16`, `enable_thinking=False`)
- **Adapter:** LoRA `r=32`, `lora_alpha=64`, `lora_dropout=0.05` on attention and MLP projections
- **Training set:** 789 approved rows (`268` synthetic work chat, `173` QMSum, `152` MeetingBank, `115` Enron email threads, `81` DialogSum)
- **Stage 1 SFT:** `lr=8e-5`, 3 epochs, max sequence length `2048` (zero truncated rows; max `1,437` tokens)
- **Stage 2 DPO:** 100% on-policy pairs (`68` mined Stage 1 failure pairs), `beta=0.15`, `lr=5e-6`, `loss_type=["sigmoid", "sft"]` with `[1.0, 0.25]` weights, `9.57 GB` peak VRAM on one L4 GPU

## Limitations and licensing

- **Parity, not dominance:** Composite scores are at parity with 6-shot DeepSeek V4.1 Flash. On dev, DeepSeek leads raw extraction while the tuned 4B model leads restraint. The DPO vs. SFT dev delta (`+1.07`) has a 95% bootstrap CI of `[-1.53, +3.64]`.
- **Real vs. synthetic gap:** Dev `PosOwner` is `93.5%` on synthetic chats vs. `36.3%` on real public sources. Real-source `ActR` is `94.8%` on SFT vs. `79.3%` on DPO.
- **English only:** Trained and tested on English text.
- **Non-commercial license (`CC BY-NC-SA 4.0`):** While `Qwen/Qwen3.5-4B` is Apache-2.0, training included DialogSum (`CC BY-NC-SA 4.0`) and MeetingBank. Do not use these weights in commercial products without retraining on commercial-clean data.
