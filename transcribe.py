"""
transcribe.py
=============
Simple single-shot batch transcription using WhisperX (no VAD).

All audio in each file is sent directly to WhisperX without any
pre-filtering. This is faster than VAD-gated transcription but may
produce more noise/hallucinations on recordings with long silences.

Compare with vad_transcribe.py, which pre-filters silence before
sending audio to WhisperX.

Requirements:
    pip install whisperx torch

Usage:
    Edit INPUT_DIR and OUTPUT_DIR at the bottom of this file, then run:
        python transcribe.py
"""

import torch
from pathlib import Path

import whisperx


def format_segments(segments: list[dict]) -> str:
    """Join WhisperX segment text blocks into a single newline-separated string.

    Args:
        segments: List of segment dicts from whisperx result["segments"].
                  Each dict is expected to have a "text" key.

    Returns:
        Transcript text, one segment per line, leading/trailing whitespace stripped.
    """
    return "\n".join(seg["text"].strip() for seg in segments if "text" in seg)


def batch_transcribe(input_dir: str | Path, output_dir: str | Path) -> None:
    """Transcribe all WAV files in input_dir and save results as .txt files.

    Files are processed in sorted order (alphabetical / numeric) to give
    deterministic output. The WhisperX model is loaded once and reused.

    Args:
        input_dir:  Directory containing .wav files to transcribe.
        output_dir: Directory where .txt transcripts will be written.
                    Created automatically if it does not exist.
    """
    input_dir  = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = whisperx.load_model(
        "large-v3",
        device       = "cuda",
        compute_type = "float16",
        language     = "en",
    )

    for wav_file in sorted(input_dir.glob("*.wav")):
        print(f"Transcribing {wav_file.name}...")

        audio    = whisperx.load_audio(str(wav_file))
        result   = model.transcribe(audio, batch_size=16)
        txt_out  = format_segments(result["segments"])

        out_path = output_dir / f"{wav_file.stem}.txt"
        out_path.write_text(txt_out, encoding="utf-8")

        print(f"  Saved → {out_path}")


# ---------------------------------------------------------------------------
# Entry point — edit these paths before running
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    INPUT_DIR  = "/path/to/input_wavs"
    OUTPUT_DIR = "/path/to/output_transcriptions"

    batch_transcribe(INPUT_DIR, OUTPUT_DIR)
