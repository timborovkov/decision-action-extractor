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

> **Important for Colab users:** Click the **Open in Colab** badge below (not Hugging Face's auto-generated "Use this model -> Open in Colab" stub). Our notebook installs the package, sets the exact training system prompt, runs two automatic Base vs. Fine-Tuned smoke tests, and launches an interactive Gradio UI on a free T4 or L4 GPU.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timborovkov/decision-action-extractor/blob/main/notebooks/decision_action_extractor.ipynb)

Or run the merged `Q4_K_M` GGUF locally with Ollama using the provided [`Modelfile`](https://huggingface.co/timborovkov/qwen3.5-4b-decision-extractor-GGUF/blob/main/Modelfile) (which bakes in the exact system prompt and stop tokens):

```bash
curl -sLO https://huggingface.co/timborovkov/qwen3.5-4b-decision-extractor-GGUF/resolve/main/Modelfile
ollama create decision-extractor -f Modelfile
ollama run decision-extractor
```

## How to prompt this model

Pass the exact training system prompt below (`md5=e95b6e11`) as the `system` message, and paste the **raw chat log, email thread, or meeting transcript directly** as the `user` message (do not wrap the user message in extra instructions).

**Required system prompt:**
```text
You extract structured decisions, action items, and open questions from raw notes, chat logs, or meeting transcripts.

Rules:
- Extract ONLY what is stated or clearly implied in the text. Never invent facts or owners.
- Use a short owner name or role without "@" (e.g., "Maya", "City Council", "City Clerk"), or "Unassigned" if unclear.
- Leave "due_or_context" as "" when no deadline or extra context is mentioned.
- Keep "source_quote" short and verbatim from the input (do not paraphrase or fix typos).
- If a section has no items, return an empty list [].
- Return ONLY a valid JSON object matching this exact structure (no markdown fences or extra prose):
{
  "decisions": [{"decision": "string", "source_quote": "string"}],
  "action_items": [{"task": "string", "owner": "string", "due_or_context": "string"}],
  "open_questions": ["string"]
}
```

**Required decoding settings:**
- `enable_thinking=False` in `apply_chat_template` (or prefill `<think>\n\n</think>\n\n` in raw templates)
- `do_sample=False` (or `temperature=0`)
- `eos_token_id=[248046, 248044]` (`<|im_end|>` and `<|endoftext|>`) so standalone inference stops cleanly at the end of the turn

## How it works

![How it works: inference pipeline and two-stage training](assets/how_it_works.jpg)

The production chunker, negation-checked quote guard, owner-grounding guard, and adjacent-chunk deduplicator live in the companion Python package at [github.com/timborovkov/decision-action-extractor](https://github.com/timborovkov/decision-action-extractor).

## Python quickstart

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base_id = "Qwen/Qwen3.5-4B"
adapter_id = "timborovkov/qwen3.5-4b-decision-extractor"  # pass revision="dpo" for Stage 2 DPO

tokenizer = AutoTokenizer.from_pretrained(base_id)
base_model = AutoModelForImageTextToText.from_pretrained(
    base_id, dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base_model, adapter_id).eval()

system_prompt = '''You extract structured decisions, action items, and open questions from raw notes, chat logs, or meeting transcripts.

Rules:
- Extract ONLY what is stated or clearly implied in the text. Never invent facts or owners.
- Use a short owner name or role without "@" (e.g., "Maya", "City Council", "City Clerk"), or "Unassigned" if unclear.
- Leave "due_or_context" as "" when no deadline or extra context is mentioned.
- Keep "source_quote" short and verbatim from the input (do not paraphrase or fix typos).
- If a section has no items, return an empty list [].
- Return ONLY a valid JSON object matching this exact structure (no markdown fences or extra prose):
{
  "decisions": [{"decision": "string", "source_quote": "string"}],
  "action_items": [{"task": "string", "owner": "string", "due_or_context": "string"}],
  "open_questions": ["string"]
}'''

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
