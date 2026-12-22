"""Gradio demo app for the Decision & Action Extractor."""

from __future__ import annotations

import argparse
import json

from decision_extractor.inference import DecisionExtractor

SAMPLE_THREAD = """[10:14] @maya: Quick Friday kudos, great launch everyone!
[10:15] @dev: Should we move EU billing to Stripe or Adyen?
[10:16] @maya: Let's stay on Stripe for Q3 and revisit in October.
[10:17] @sam: Makes sense. I'll update the billing runbook by Wednesday.
[10:18] @dev: Do we need legal sign-off on the new VAT wording?"""


def launch_demo(base_model: str, adapter: str | None, precision: str, share: bool) -> None:
    import gradio as gr

    extractor = DecisionExtractor(
        base_model_id=base_model,
        adapter_path=adapter,
        precision=precision,
    )

    def run_extract(text: str, max_chars: int, owner_guard: bool):
        report = extractor.extract(
            text,
            max_chars=int(max_chars),
            enable_owner_guard=owner_guard,
        )
        meta = {
            "chunks": report.num_chunks,
            "retried_chunks": report.retried_chunks,
            "failed_chunks": report.failed_chunks,
            "dropped_ungrounded_quotes": report.dropped_ungrounded_quotes,
            "reassigned_ungrounded_owners": report.reassigned_ungrounded_owners,
            "warnings": report.warnings,
        }
        return report.result.model_dump_json(indent=2), json.dumps(meta, indent=2)

    with gr.Blocks(title="Decision & Action Extractor (Qwen3.5-4B LoRA)") as demo:
        gr.Markdown(
            "# Decision & Action Extractor\n"
            "Extracts grounded decisions, action items, and open questions from chats, emails, and transcripts."
        )
        with gr.Row():
            inp = gr.Textbox(label="Input thread or transcript", value=SAMPLE_THREAD, lines=12)
        with gr.Row():
            max_chars = gr.Slider(800, 3200, value=2200, step=100, label="Chunk size (chars)")
            owner_guard = gr.Checkbox(value=True, label="Enable owner-grounding guard")
        btn = gr.Button("Extract", variant="primary")
        with gr.Row():
            out_json = gr.Code(label="Strict JSON output", language="json")
            out_meta = gr.Code(label="Extraction diagnostics", language="json")
        btn.click(run_extract, inputs=[inp, max_chars, owner_guard], outputs=[out_json, out_meta])

    demo.launch(share=share)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter", default=None)
    p.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--share", action="store_true")
    args = p.parse_args()
    launch_demo(args.base_model, args.adapter, args.precision, args.share)
