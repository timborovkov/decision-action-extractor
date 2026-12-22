"""Hugging Face Free CPU Space for Decision & Action Extractor (Qwen3.5-4B SFT Q4_K_M GGUF)."""

from __future__ import annotations

import json
import os
import subprocess
import time
from typing import List, Tuple

import gradio as gr
import httpx
from huggingface_hub import hf_hub_download

from decision_extractor.chunker import chunk_transcript
from decision_extractor.dedup import merge_chunk_extractions
from decision_extractor.grounding import ground_action_owners, ground_decisions
from decision_extractor.schema import SYSTEM_PROMPT, ExtractionResult, parse_strict_json

GGUF_REPO = os.environ.get("GGUF_REPO", "timborovkov/qwen3.5-4b-decision-extractor-GGUF")
GGUF_FILE = os.environ.get("GGUF_FILE", "qwen3.5-4b-decision-extractor-sft-Q4_K_M.gguf")
LLAMA_URL = "http://127.0.0.1:8080"
N_THREADS = int(os.environ.get("LLAMA_THREADS", str(max(2, os.cpu_count() or 2))))

PRESETS = {
    "Messy Slack thread (decisions + owner + question)": """[10:14] @maya: Quick Friday kudos, great launch everyone!
[10:15] @dev: Should we move EU billing to Stripe or Adyen?
[10:16] @maya: Let's stay on Stripe for Q3 and revisit in October.
[10:17] @sam: Makes sense. I'll update the billing runbook by Wednesday.
[10:18] @dev: Do we need legal sign-off on the new VAT wording?""",
    "Pure banter & kudos (silence test)": """[17:04] #recruiting-general @kendra: Quick Friday victory lap, we just hit 100% of our Q2 engineering hiring goal two weeks early!
[17:05] @samir: 18 signed offers and a 91% acceptance rate!! My tabs can finally rest.
[17:06] @chloe: Seriously could not have built the platform team without you all.
[17:08] @elena: Powered purely by iced matcha and calendar color coding. Tacos next Friday are well earned!""",
    "Decision reversal + unassigned task": """[18:15] Offsite planning
Camille: Hotel quotes came back. Lisbon is 40% over budget for October.
Rafi: Wait, did downtown Austin come in under the cap?
Camille: Yeah Austin is $1,850 per person including flights.
Nora: +1 totally fine switching to Austin.
Camille: Okay scratch Lisbon, let's book the downtown Austin hotel instead and set a $2,200 cap per attendee.
Nora: I'll sign the Austin room-block contract by Wednesday.
Rafi: Someone also needs to collect dietary restrictions from all 85 attendees before April 10.
Camille: Do we know if the company covers visa rush fees for the two engineers flying from Warsaw?""",
    "Short email thread": """From: Priya Nair <priya@acme.io>
To: Infra Team
Subject: Sunday Postgres maintenance window

Team,
After reviewing the dry run with Alex, we are going with per-shard logical replication cutovers during Sunday 02:00 UTC maintenance instead of in-place pg_upgrade.
Alex will post the cutover checklist in #infra-ops by Friday noon.
Still open: whether analytics read replicas need to be paused during shard 4 cutover.""",
}


def start_llama_server() -> subprocess.Popen:
    print(f"Downloading {GGUF_REPO}/{GGUF_FILE}...", flush=True)
    model_path = hf_hub_download(repo_id=GGUF_REPO, filename=GGUF_FILE)
    print(f"Starting llama-server on CPU ({N_THREADS} threads) with {model_path}...", flush=True)
    proc = subprocess.Popen(
        [
            "llama-server",
            "--model",
            model_path,
            "--host",
            "127.0.0.1",
            "--port",
            "8080",
            "--ctx-size",
            "2048",
            "--threads",
            str(N_THREADS),
            "--parallel",
            "1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    deadline = time.time() + 180
    while time.time() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read().decode("utf-8", errors="ignore") if proc.stdout else ""
            raise RuntimeError(f"llama-server exited early ({proc.returncode}):\n{out[-2000:]}")
        try:
            r = httpx.get(f"{LLAMA_URL}/health", timeout=2.0)
            if r.status_code == 200:
                print("llama-server is healthy and ready.", flush=True)
                return proc
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError("Timed out waiting for llama-server /health")


def format_qwen35_prompt(chunk_text: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{chunk_text}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def call_llama(chunk_text: str, max_tokens: int = 512) -> str:
    payload = {
        "prompt": format_qwen35_prompt(chunk_text),
        "n_predict": max_tokens,
        "temperature": 0.0,
        "repeat_penalty": 1.08,
        "stop": ["<|im_end|>", "<|endoftext|>"],
        "cache_prompt": True,
    }
    resp = httpx.post(f"{LLAMA_URL}/completion", json=payload, timeout=180.0)
    resp.raise_for_status()
    return resp.json().get("content", "").strip()


def format_markdown(result: ExtractionResult) -> str:
    if not result.decisions and not result.action_items and not result.open_questions:
        return "### No actionable items found\n\nThe model stayed silent (`decisions: []`, `action_items: []`, `open_questions: []`)."

    parts: List[str] = []
    if result.decisions:
        parts.append("### Decisions")
        for d in result.decisions:
            parts.append(f"- **{d.decision}**\n  > *\"{d.source_quote}\"*")
    if result.action_items:
        parts.append("### Action items")
        for a in result.action_items:
            due = f" · _{a.due_or_context}_" if a.due_or_context else ""
            parts.append(f"- **{a.owner}:** {a.task}{due}")
    if result.open_questions:
        parts.append("### Open questions")
        for q in result.open_questions:
            parts.append(f"- {q}")
    return "\n\n".join(parts)


def run_extraction(text: str, enable_owner_guard: bool) -> Tuple[str, str, str]:
    t0 = time.time()
    chunks = chunk_transcript(text or "", max_chars=2200, overlap_chars=300)
    if not chunks:
        empty = ExtractionResult(decisions=[], action_items=[], open_questions=[])
        return format_markdown(empty), empty.model_dump_json(indent=2), json.dumps({"chunks": 0}, indent=2)

    if len(chunks) > 4:
        chunks = chunks[:4]
        trunc_note = "Input capped at 4 chunks (~8,000 chars) on the free CPU demo."
    else:
        trunc_note = None

    chunk_results: List[ExtractionResult] = []
    retried = 0
    failed = 0
    dropped_quotes = 0
    reassigned_owners = 0
    warnings: List[str] = [trunc_note] if trunc_note else []

    for idx, ch in enumerate(chunks):
        raw = call_llama(ch, max_tokens=512)
        parsed, err = parse_strict_json(raw)
        if parsed is None:
            retried += 1
            raw = call_llama(ch, max_tokens=768)
            parsed, err = parse_strict_json(raw)
        if parsed is None:
            failed += 1
            warnings.append(f"Chunk {idx} failed strict JSON parse ({err}).")
            chunk_results.append(ExtractionResult(decisions=[], action_items=[], open_questions=[]))
            continue

        kept_dec, dropped_dec = ground_decisions(parsed.decisions, ch)
        dropped_quotes += len(dropped_dec)
        if enable_owner_guard:
            grounded_acts, reassigned = ground_action_owners(parsed.action_items, ch)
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
    elapsed = round(time.time() - t0, 2)
    diag = {
        "model": f"{GGUF_REPO}/{GGUF_FILE}",
        "elapsed_seconds": elapsed,
        "chunks_processed": len(chunks),
        "retried_chunks": retried,
        "failed_chunks": failed,
        "dropped_ungrounded_quotes": dropped_quotes,
        "reassigned_ungrounded_owners": reassigned_owners,
        "warnings": warnings,
    }
    return format_markdown(merged), merged.model_dump_json(indent=2), json.dumps(diag, indent=2)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Decision & Action Extractor (Qwen3.5-4B)") as demo:
        gr.Markdown(
            "# Decision & Action Extractor (`Qwen3.5-4B` LoRA SFT · `Q4_K_M` GGUF)\n"
            "Paste a chat thread, email, or meeting snippet to extract grounded decisions (with verbatim quotes), "
            "action items with owners, and open questions. Running live on a free CPU Space (~15–35s per thread).\n\n"
            "[Model Card](https://huggingface.co/timborovkov/qwen3.5-4b-decision-extractor) · "
            "[GGUF Weights](https://huggingface.co/timborovkov/qwen3.5-4b-decision-extractor-GGUF) · "
            "[GitHub Repo](https://github.com/timborovkov/decision-action-extractor)"
        )

        with gr.Row():
            preset_dd = gr.Dropdown(
                choices=list(PRESETS.keys()),
                value="Messy Slack thread (decisions + owner + question)",
                label="Load an example",
            )
            owner_guard = gr.Checkbox(value=True, label="Enable owner-grounding guard")

        input_box = gr.Textbox(
            label="Input chat, email, or meeting transcript",
            value=PRESETS["Messy Slack thread (decisions + owner + question)"],
            lines=9,
        )
        run_btn = gr.Button("Extract Decisions & Actions", variant="primary")

        with gr.Row():
            pretty_out = gr.Markdown(label="Extracted summary")
        with gr.Row():
            json_out = gr.Code(label="Strict JSON output", language="json")
            diag_out = gr.Code(label="Grounding & runtime diagnostics", language="json")

        preset_dd.change(lambda name: PRESETS[name], inputs=preset_dd, outputs=input_box)
        run_btn.click(run_extraction, inputs=[input_box, owner_guard], outputs=[pretty_out, json_out, diag_out])

    return demo


if __name__ == "__main__":
    start_llama_server()
    app = build_ui()
    app.launch(server_name="0.0.0.0", server_port=7860)
