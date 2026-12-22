# Methodology, evaluation, and design notes

This document explains how the `Qwen/Qwen3.5-4B` decision and action extractor was trained, evaluated, and hardened after two independent adversarial code reviews.

## Problem formulation

Small models often hallucinate decisions from casual chat banter, paraphrase quotes instead of copying verbatim text, or invent owners not present in the thread. Training targets four strict behaviors:

1. Return strict JSON matching `ExtractionResult` (`extra="forbid"`, all three top-level keys required).
2. Stay silent (`[]`) when a thread contains no explicit decisions, no action commitments, or nothing actionable.
3. Copy every `source_quote` verbatim from the input text.
4. Keep inference fast and deterministic on one GPU (`bf16`, `max_new_tokens=512`, `eos_token_id=[248046, 248044]`).

## Dataset composition and provenance

The training and evaluation dataset (`1,009` approved rows: `789` train, `160` dev, `60` lockbox) combines five sources:

| Source | Train | Dev | Lockbox | Origin and license status |
|---|---:|---:|---:|---|
| `work_chat` | 268 | 45 | 0 | Synthetic workplace chats created for this project (included in `data/synthetic_dataset.jsonl`) |
| `ood_stress` | 0 | 20 | 10 | Synthetic operational formats created for this project (included in `data/synthetic_dataset.jsonl`) |
| `qmsum` | 173 | 20 | 15 | Public meeting transcripts (MIT upstream / Apache-2.0 cleaned mirror) |
| `meetingbank` | 152 | 35 | 10 | City council transcripts (NC-SA / NC-ND license conflict; excluded from repo) |
| `dialogsum` | 81 | 20 | 10 | Everyday dialogues (`CC BY-NC-SA 4.0`; excluded from repo) |
| `email_thread` | 115 | 20 | 15 | Enron corporate emails (unlicensed, contains PII; excluded from repo) |

### Known dataset caveats

- **Synthetic share:** `34%` of training rows and `41%` of dev rows are synthetic. Models score much higher on synthetic chats (`93.5%` dev `PosOwner`) than on real public corpora (`36.3%` dev `PosOwner`).
- **Lockbox overlap:** `6` of the `15` lockbox email rows (`lockbox_em_01`, `02`, `03`, `04`, `11`, `12`) share underlying Enron threads with dev email rows (`em_v4_eval_05`, `06`, `15`, `16`, `04`, `07`). `scripts/compare_adapters_colab.py` excludes those 6 IDs by default.
- **Label agreement:** Comparing duplicated threads revealed gold-label disagreement on 3 of 4 non-empty pairs, indicating measurable annotation noise in the benchmark ceiling.

## Training recipe

### Stage 1: `bf16` LoRA SFT

- Base model: `Qwen/Qwen3.5-4B` with `enable_thinking=False`.
- LoRA rank `r=32`, `alpha=64`, dropout `0.05` across attention and MLP projections.
- 3 epochs, `lr=8e-5`, max sequence length `2048` (longest training sequence is `1,437` tokens; zero truncated rows).
- Result: strong jump over untuned base (`58.69` to `75.84` dev composite; `46.38` to `64.14` lockbox), `96.1%` dev action restraint, and `94.4%` lockbox action restraint.

### Stage 2: On-policy DPO

- Mined `68` on-policy failure pairs from the Stage 1 model using identical decoding (`OutputOnlyRepetitionPenaltyLogitsProcessor` at `1.08`).
- Trained with `beta=0.15`, `lr=5e-6`, `loss_type=["sigmoid", "sft"]` (`[1.0, 0.25]`), and TRL's built-in `ref` adapter copy (`9.57 GB` peak VRAM on one L4 GPU).
- Result: pushed decision restraint to `100.0%` across all `98` zero-decision rows and lifted action recall (`+9.2` dev, `+13.2` lockbox), while reducing dev action restraint (`96.1%` to `84.4%`) and decision recall (`-4.5` dev, `-9.0` lockbox). Paired bootstrap 95% CI on dev composite delta is `[-1.53, +3.64]`.

## Scoring and promotion gates

`src/decision_extractor/scorer.py` implements the canonical evaluator:

- **1-to-1 matching:** Optimal linear assignment (`scipy.optimize.linear_sum_assignment`) over `all-MiniLM-L6-v2` cosine similarities with a `0.45` floor.
- **Task-bound and decoupled owners:** Action items match at `0.72` task similarity; owners match on whole word tokens (preventing `"Al"` from matching `"Alice"`). Both task-bound owner F1 and matched-pair owner accuracy are reported.
- **Due dates and context:** `due_or_context` is scored separately on matched action pairs.
- **Composite quality:** `0.65 * mean(Dec F1, Act F1, OQ F1, PosOwner) + 0.35 * mean(DecR, ActR, FullR)`. An always-empty predictor scores `35.0`.
- **Promotion gate (`passes_promotion_gate`):** Requires bootstrap lower bound `boot_lo > 0`, `json_valid_pct >= 99.0%`, `quote_grounded_pct >= 98.0%`, and bounded restraint drops on all three restraint metrics (`DecR`, `ActR`, `FullR`).

## Hardening applied before release

Two adversarial code reviews caught concrete production bugs fixed in `src/decision_extractor/`:

1. **Explicit Qwen3.5 EOS tokens:** Added `eos_token_id=[248046, 248044]` to every `generate()` call and to packaged `generation_config.json` files so standalone inference stops at `<|im_end|>`.
2. **Same-chunk and boilerplate-quote merge bug:** `merge_chunk_extractions` never merges items within one chunk and requires both decision similarity and quote similarity across adjacent chunks.
3. **Negation-flip quote guard:** `find_grounded_quote` rejects fuzzy snaps whose negation tokens differ from the predicted quote.
4. **Owner-grounding guard:** `ground_action_owners` downgrades hallucinated owners not grounded in the source chunk to `"Unassigned"`.
5. **Timestamped speaker chunking:** `extract_speaker_prefix` handles `[09:12] Lena:` and `[17:04] #channel @user:` prefixes without splitting on the timestamp colon.
6. **Clean adapter packaging:** `decision-extract package-adapter` strips any stray TRL `ref/` subfolder and writes `generation_config.json`.
