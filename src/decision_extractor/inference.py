"""Inference runtime with explicit EOS IDs, output-only repetition penalty, batching, and truncation retry."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .chunker import chunk_transcript
from .dedup import merge_chunk_extractions
from .grounding import ground_action_owners, ground_decisions
from .schema import QWEN35_EOS_TOKEN_IDS, SYSTEM_PROMPT, ExtractionResult, parse_strict_json


class OutputOnlyRepetitionPenaltyLogitsProcessor:
    """Apply CTRL-style repetition penalty ONLY to generated tokens, never the prompt.

    Preserves verbatim `source_quote` copying while curbing greedy decode loops.
    Compatible with transformers LogitsProcessorList without importing torch at module import time.
    """

    def __init__(self, prompt_len: int, penalty: float = 1.08) -> None:
        if penalty <= 0:
            raise ValueError("penalty must be positive")
        self.prompt_len = int(prompt_len)
        self.penalty = float(penalty)

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if self.penalty == 1.0 or input_ids.shape[1] <= self.prompt_len:
            return scores
        import torch

        gen_ids = input_ids[:, self.prompt_len :]
        gathered = torch.gather(scores, 1, gen_ids)
        penalized = torch.where(
            gathered < 0,
            gathered * self.penalty,
            gathered / self.penalty,
        )
        return scores.scatter(1, gen_ids, penalized)


def build_generation_kwargs(
    prompt_len: int,
    max_new_tokens: int = 512,
    repetition_penalty: float = 1.08,
    pad_token_id: int = 248044,
    eos_token_ids: Sequence[int] = QWEN35_EOS_TOKEN_IDS,
) -> Dict[str, Any]:
    """Build deterministic generation kwargs with explicit Qwen3.5 EOS stop tokens."""
    kwargs: Dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "eos_token_id": list(eos_token_ids),
        "pad_token_id": int(pad_token_id),
    }
    if repetition_penalty != 1.0:
        kwargs["logits_processor"] = [
            OutputOnlyRepetitionPenaltyLogitsProcessor(
                prompt_len=prompt_len,
                penalty=repetition_penalty,
            )
        ]
    return kwargs


@dataclass
class ExtractionReport:
    result: ExtractionResult
    num_chunks: int
    retried_chunks: int = 0
    failed_chunks: List[int] = field(default_factory=list)
    dropped_ungrounded_quotes: int = 0
    reassigned_ungrounded_owners: int = 0
    warnings: List[str] = field(default_factory=list)


class DecisionExtractor:
    """Batched, chunked, grounded inference wrapper for Qwen3.5-4B + LoRA."""

    def __init__(
        self,
        base_model_id: str = "Qwen/Qwen3.5-4B",
        adapter_path: Optional[str] = None,
        adapter_revision: str = "main",
        precision: str = "bf16",
        repetition_penalty: float = 1.08,
        device_map: str = "auto",
    ) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        if precision == "bf16":
            dtype = torch.bfloat16
        elif precision == "fp16":
            warnings.warn(
                "fp16 has not been benchmarked against bf16 on Qwen3.5-4B linear-attention layers; "
                "prefer bf16 on Ampere+ GPUs.",
                UserWarning,
                stacklevel=2,
            )
            dtype = torch.float16
        elif precision == "fp32":
            dtype = torch.float32
        else:
            raise ValueError(f"Unsupported precision: {precision}")

        self.base_model_id = base_model_id
        self.adapter_path = adapter_path
        self.adapter_revision = adapter_revision
        self.precision = precision
        self.repetition_penalty = float(repetition_penalty)

        self.tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = QWEN35_EOS_TOKEN_IDS[-1]

        model = AutoModelForImageTextToText.from_pretrained(
            base_model_id,
            dtype=dtype,
            device_map=device_map,
        )
        self.has_lora = False
        if adapter_path:
            import os
            from peft import PeftModel

            if os.path.exists(adapter_path):
                model = PeftModel.from_pretrained(model, adapter_path)
            else:
                model = PeftModel.from_pretrained(model, adapter_path, revision=adapter_revision)
            model.to(dtype)
            self.has_lora = True
        model.eval()
        self.model = model

    def _format_prompt(self, chunk_text: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": chunk_text},
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def _generate_batch(
        self,
        chunks: Sequence[str],
        max_new_tokens: int,
        use_lora: bool = True,
    ) -> List[str]:
        import contextlib
        import torch
        from transformers import LogitsProcessorList

        prompts = [self._format_prompt(c) for c in chunks]
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(self.model.device)

        prompt_len = int(inputs["input_ids"].shape[1])
        gen_kwargs = build_generation_kwargs(
            prompt_len=prompt_len,
            max_new_tokens=max_new_tokens,
            repetition_penalty=self.repetition_penalty,
            pad_token_id=int(self.tokenizer.pad_token_id),
        )
        if "logits_processor" in gen_kwargs:
            gen_kwargs["logits_processor"] = LogitsProcessorList(gen_kwargs["logits_processor"])

        ctx = self.model.disable_adapter() if (self.has_lora and not use_lora) else contextlib.nullcontext()
        with ctx, torch.inference_mode():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        decoded: List[str] = []
        for row_ids in output_ids:
            gen_part = row_ids[prompt_len:]
            decoded.append(self.tokenizer.decode(gen_part, skip_special_tokens=True).strip())
        return decoded

    def extract(
        self,
        text: str,
        max_chars: int = 2200,
        overlap_chars: int = 300,
        batch_size: int = 8,
        max_new_tokens: int = 512,
        retry_max_new_tokens: int = 768,
        enable_owner_guard: bool = True,
        use_lora: bool = True,
    ) -> ExtractionReport:
        chunks = chunk_transcript(text, max_chars=max_chars, overlap_chars=overlap_chars)
        if not chunks:
            empty = ExtractionResult(decisions=[], action_items=[], open_questions=[])
            return ExtractionReport(result=empty, num_chunks=0)

        raw_outputs: List[str] = []
        for start in range(0, len(chunks), batch_size):
            raw_outputs.extend(
                self._generate_batch(
                    chunks[start : start + batch_size],
                    max_new_tokens=max_new_tokens,
                    use_lora=use_lora,
                )
            )

        chunk_results: List[ExtractionResult] = []
        retried = 0
        failed: List[int] = []
        dropped_quotes = 0
        reassigned_owners = 0
        warn_msgs: List[str] = []

        for idx, (chunk, raw) in enumerate(zip(chunks, raw_outputs)):
            parsed, err = parse_strict_json(raw)
            if parsed is None and retry_max_new_tokens > max_new_tokens:
                retried += 1
                retry_raw = self._generate_batch([chunk], retry_max_new_tokens, use_lora=use_lora)[0]
                parsed, err = parse_strict_json(retry_raw)

            if parsed is None:
                failed.append(idx)
                warn_msgs.append(f"Chunk {idx} failed strict JSON parse ({err}); skipped.")
                chunk_results.append(ExtractionResult(decisions=[], action_items=[], open_questions=[]))
                continue

            kept_dec, dropped_dec = ground_decisions(parsed.decisions, chunk)
            dropped_quotes += len(dropped_dec)

            if enable_owner_guard:
                grounded_acts, reassigned = ground_action_owners(parsed.action_items, chunk)
                reassigned_owners += len(reassigned)
            else:
                grounded_acts = list(parsed.action_items)

            chunk_results.append(
                ExtractionResult(
                    decisions=kept_dec,
                    action_items=grounded_acts,
                    open_questions=list(parsed.open_questions),
                )
            )

        merged = merge_chunk_extractions(chunk_results)
        return ExtractionReport(
            result=merged,
            num_chunks=len(chunks),
            retried_chunks=retried,
            failed_chunks=failed,
            dropped_ungrounded_quotes=dropped_quotes,
            reassigned_ungrounded_owners=reassigned_owners,
            warnings=warn_msgs,
        )
