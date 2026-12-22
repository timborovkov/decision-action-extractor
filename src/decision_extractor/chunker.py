"""Turn-aware overlapping transcript chunker."""

from __future__ import annotations

import re
from typing import List

# Matches optional leading timestamps/channels followed by a speaker label:
#   "[09:12] Lena: ..."
#   "[17:04] #recruiting @kendra-rec: ..."
#   "10:15 AM Alice Smith: ..."
#   "Speaker 1: ..."
_SPEAKER_PREFIX_RE = re.compile(
    r"^("
    r"(?:\[\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?\]\s*|"
    r"\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?\s+)?"
    r"(?:#[A-Za-z0-9._-]+\s+)?"
    r"[@A-Za-z0-9][^\n:]{0,38}:\s+"
    r")"
)


def extract_speaker_prefix(line: str) -> str:
    """Return the leading speaker prefix (including optional timestamp), or ''."""
    match = _SPEAKER_PREFIX_RE.match(line)
    return match.group(1) if match else ""


def _split_long_turn(line: str, max_chars: int) -> List[str]:
    """Split a single turn longer than max_chars while preserving its speaker prefix."""
    if len(line) <= max_chars:
        return [line]

    prefix = extract_speaker_prefix(line)
    # Guard against absurdly long prefixes leaving no body budget.
    if prefix and len(prefix) >= max_chars // 2:
        prefix = ""

    body = line[len(prefix) :]
    body_budget = max(80, max_chars - len(prefix))

    pieces: List[str] = []
    sentences = re.split(r"(?<=[.!?])\s+", body)
    buf = ""
    for sent in sentences:
        if len(sent) > body_budget:
            if buf:
                pieces.append(prefix + buf.strip())
                buf = ""
            # Hard wrap on word boundaries.
            words = sent.split()
            cur = ""
            for w in words:
                if len(w) > body_budget:
                    if cur:
                        pieces.append(prefix + cur.strip())
                        cur = ""
                    for i in range(0, len(w), body_budget):
                        pieces.append(prefix + w[i : i + body_budget])
                elif not cur:
                    cur = w
                elif len(cur) + 1 + len(w) <= body_budget:
                    cur += " " + w
                else:
                    pieces.append(prefix + cur.strip())
                    cur = w
            if cur:
                pieces.append(prefix + cur.strip())
        elif not buf:
            buf = sent
        elif len(buf) + 1 + len(sent) <= body_budget:
            buf += " " + sent
        else:
            pieces.append(prefix + buf.strip())
            buf = sent

    if buf:
        pieces.append(prefix + buf.strip())

    return pieces


def chunk_transcript(
    text: str,
    max_chars: int = 2200,
    overlap_chars: int = 300,
) -> List[str]:
    """Split a transcript into turn-aware overlapping chunks without dropping text."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars")

    raw_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    units: List[str] = []
    for ln in raw_lines:
        units.extend(_split_long_turn(ln, max_chars=max_chars))

    chunks: List[str] = []
    n = len(units)
    start = 0
    prev_end = -1

    while start < n:
        end = start
        cur_len = 0
        while end < n:
            add_len = len(units[end]) + (1 if end > start else 0)
            if end > start and cur_len + add_len > max_chars:
                break
            cur_len += add_len
            end += 1

        if end <= prev_end:
            break

        chunks.append("\n".join(units[start:end]))
        prev_end = end

        if end >= n:
            break

        # Walk back up to overlap_chars while guaranteeing forward progress.
        ov_len = 0
        next_start = end
        while next_start > start + 1:
            cand = units[next_start - 1]
            cand_len = len(cand) + (1 if next_start < end else 0)
            if ov_len + cand_len > overlap_chars:
                break
            ov_len += cand_len
            next_start -= 1

        start = next_start

    return chunks
