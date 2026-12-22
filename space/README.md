---
title: Decision & Action Extractor (Qwen3.5-4B)
emoji: 📋
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
models:
  - timborovkov/qwen3.5-4b-decision-extractor
  - timborovkov/qwen3.5-4b-decision-extractor-GGUF
pinned: false
license: apache-2.0
short_description: Grounded decisions, action items & open questions (Qwen3.5-4B)
---

# Decision & Action Extractor (Live CPU Demo)

Interactive demo of [`timborovkov/qwen3.5-4b-decision-extractor`](https://huggingface.co/timborovkov/qwen3.5-4b-decision-extractor) (Stage 1 SFT, `Q4_K_M` GGUF) running on Hugging Face's free CPU tier via `llama.cpp` `llama-server` plus the production chunking, negation-checked verbatim quote grounding, owner grounding, and cross-chunk deduplication pipeline from [github.com/timborovkov/decision-action-extractor](https://github.com/timborovkov/decision-action-extractor).
