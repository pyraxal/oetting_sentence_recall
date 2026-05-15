"""
vad_transcribe.py
=================
VAD-gated batch transcription using WebRTC VAD + WhisperX.

Pipeline:
    1. Convert each audio file to 16kHz / mono / 16-bit WAV.
    2. Run WebRTC VAD to detect speech segments (skipping silence).
    3. Transcribe each speech chunk with WhisperX (large-v3, CUDA).
    4. Save one .txt transcript per input file.

This approach is more noise-tolerant than single-shot transcription
because silence and background noise are excluded before Whisper sees
the audio.

Requirements:
    pip install pydub webrtcvad whisperx torch

Usage:
    Edit the INPUT_DIR / OUTPUT_DIR paths at the bottom of this file,
    then run:
        python vad_transcribe.py
"""

import collections
import contextlib
import wave
from pathlib import Path, PurePath

import torch
import webrtcvad
import whisperx
from pydub import AudioSegment


# ---------------------------------------------------------------------------
# Audio preprocessing
# ---------------------------------------------------------------------------

def convert_to_wav(input_file: str | Path, output_file: str | Path) -> None:
    """Convert any pydub-supported audio file to 16kHz / mono / 16-bit WAV.

    WhisperX and WebRTC VAD both require this format.

    Args:
        input_file:  Path to the source audio (mp3, m4a, flac, wav, …).
        output_file: Destination path for the converted WAV.
    """
    audio = AudioSegment.from_file(input_file)
    audio = audio.set_channels(1).set_frame_rate(16000).set_sample_width(2)
    audio.export(output_file, format="wav")


# ---------------------------------------------------------------------------
# VAD helpers
# ---------------------------------------------------------------------------

class Frame:
    """A short slice of raw PCM audio with timing metadata."""

    def __init__(self, bytes_: bytes, timestamp: float, duration: float) -> None:
        self.bytes     = bytes_
        self.timestamp = timestamp
        self.duration  = duration


def frame_generator(frame_duration_ms: int, audio: bytes, sample_rate: int):
    """Yield fixed-duration PCM frames from a raw audio byte string.

    Args:
        frame_duration_ms: Duration of each frame in milliseconds (10, 20, or 30).
        audio:             Raw PCM bytes (16-bit, mono).
        sample_rate:       Sample rate in Hz (must be 8000, 16000, 32000, or 48000
                           for WebRTC VAD).

    Yields:
        Frame objects with .bytes, .timestamp, .duration.
    """
    # bytes per frame: sample_rate * (ms/1000) * 2 bytes per sample
    n         = int(sample_rate * (frame_duration_ms / 1000.0) * 2)
    offset    = 0
    timestamp = 0.0
    duration  = (float(n) / sample_rate) / 2.0

    while offset + n < len(audio):
        yield Frame(audio[offset:offset + n], timestamp, duration)
        timestamp += duration
        offset    += n


def vad_collector(
    sample_rate: int,
    frame_duration_ms: int,
    padding_duration_ms: int,
    vad: webrtcvad.Vad,
    frames,
):
    """Yield (segment_type, start_sec, end_sec) tuples from a frame stream.

    Uses a ring-buffer approach: speech is triggered when >90% of the
    padding window is voiced, and released when >90% is unvoiced.

    Args:
        sample_rate:         Audio sample rate in Hz.
        frame_duration_ms:   Duration of each input frame in ms.
        padding_duration_ms: Size of the look-ahead/look-behind ring buffer in ms.
                             Larger values reduce false triggers but add latency.
        vad:                 Initialized webrtcvad.Vad instance.
        frames:              Iterable of Frame objects.

    Yields:
        ('speech',  start_sec, end_sec)  for voiced segments.
        ('silence', start_sec, end_sec)  for gaps between voiced segments.
    """
    num_padding_frames = int(padding_duration_ms / frame_duration_ms)
    ring_buffer        = collections.deque(maxlen=num_padding_frames)
    triggered          = False
    voiced_frames      = []
    last_end_time      = 0.0

    for frame in frames:
        is_speech = vad.is_speech(frame.bytes, sample_rate)

        if not triggered:
            ring_buffer.append((frame, is_speech))
            num_voiced = len([f for f, speech in ring_buffer if speech])
            if num_voiced > 0.9 * ring_buffer.maxlen:
                triggered  = True
                start_time = frame.timestamp - (len(ring_buffer) * frame.duration)
                if start_time > last_end_time:
                    yield ("silence", last_end_time, start_time)
                voiced_frames.extend([f for f, s in ring_buffer])
                ring_buffer.clear()
        else:
            voiced_frames.append(frame)
            ring_buffer.append((frame, is_speech))
            num_unvoiced = len([f for f, speech in ring_buffer if not speech])
            if num_unvoiced > 0.9 * ring_buffer.maxlen:
                start_time    = voiced_frames[0].timestamp
                end_time      = frame.timestamp + frame.duration
                yield ("speech", start_time, end_time)
                last_end_time = end_time
                ring_buffer.clear()
                voiced_frames = []
                triggered     = False

    # Flush any remaining voiced frames at end of stream
    if voiced_frames:
        start_time = voiced_frames[0].timestamp
        end_time   = voiced_frames[-1].timestamp + voiced_frames[-1].duration
        yield ("speech", start_time, end_time)


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------

def transcribe_with_vad(input_file: str | Path, model) -> str:
    """Transcribe a single audio file using VAD-gated WhisperX inference.

    Silence segments are skipped entirely; only detected speech chunks are
    sent to WhisperX, reducing hallucinations on quiet recordings.

    Args:
        input_file: Path to any audio format supported by pydub/ffmpeg.
        model:      A loaded WhisperX model (from whisperx.load_model).

    Returns:
        Transcribed text with one paragraph per speech segment, joined by newlines.
    """
    temp_wav   = PurePath("temp_input.wav")
    chunk_path = PurePath("temp_chunk.wav")

    convert_to_wav(input_file, temp_wav)

    # Read PCM for VAD
    with contextlib.closing(wave.open(str(temp_wav), "rb")) as wf:
        sample_rate = wf.getframerate()
        pcm_data    = wf.readframes(wf.getnframes())

    # Detect speech/silence segments
    vad      = webrtcvad.Vad(2)   # aggressiveness 0 (least) – 3 (most)
    frames   = list(frame_generator(30, pcm_data, sample_rate))
    segments = list(vad_collector(sample_rate, 30, 300, vad, frames))

    full_audio = AudioSegment.from_wav(str(temp_wav))
    full_text  = []

    for seg_type, start, end in segments:
        if seg_type != "speech":
            continue

        # Extract and export the speech chunk
        chunk = full_audio[int(start * 1000): int(end * 1000)]
        chunk.export(chunk_path, format="wav")

        # Transcribe with WhisperX
        audio  = whisperx.load_audio(str(chunk_path))
        result = model.transcribe(audio, batch_size=16)

        if "segments" in result:
            text = " ".join(seg["text"].strip() for seg in result["segments"] if "text" in seg)
            full_text.append(text)

    return "\n".join(full_text)


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def transcribe_directory(input_dir: str | Path, output_dir: str | Path) -> None:
    """Transcribe all audio files in a directory using VAD-gated WhisperX.

    Supported formats: .mp3, .wav, .m4a, .flac

    The WhisperX model is loaded once and reused across all files.
    Output transcripts are saved as <stem>.txt in output_dir.

    Args:
        input_dir:  Directory containing raw audio files.
        output_dir: Directory where .txt transcripts will be written.
    """
    input_dir  = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load WhisperX once — model is large, keep outside the loop
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    model = whisperx.load_model(
        "large-v3",
        device       = "cuda",
        compute_type = "float16",
        language     = "en",
    )

    supported_extensions = {".mp3", ".wav", ".m4a", ".flac"}

    for file in input_dir.iterdir():
        if not file.is_file() or file.suffix.lower() not in supported_extensions:
            continue

        print(f"Processing {file.name}...")
        text     = transcribe_with_vad(file, model)
        out_path = output_dir / (file.stem + ".txt")

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)

        print(f"  Saved → {out_path}")


# ---------------------------------------------------------------------------
# Entry point — edit these paths before running
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    INPUT_DIR  = "/path/to/input_audio"
    OUTPUT_DIR = "/path/to/output_transcriptions"

    transcribe_directory(INPUT_DIR, OUTPUT_DIR)
