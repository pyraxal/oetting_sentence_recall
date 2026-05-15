# VAD Transcribe — Sentence Recall Scoring Pipeline

Very WIP pipeline for transcribing speech recordings and scoring
participant performance on a Sentence Recall (RSR) task, oetting in specific. 

\---

## Overview

The pipeline takes multi-day audio recordings from participants, merges them,
transcribes them (with optional custom VAD rewrite), segments the transcripts
into sentences, filters out experimenter speech, matches participant recall
attempts to ground-truth sentences, and scores each attempt. This attempts to mitagate worse audio quality, but performace is very hit or miss. 

```
audio files
    │
    ▼
audio\_merge.py          Merge multi-day WAV files per participant
    │
    ▼
transcribe.py           Single-shot WhisperX transcription
  — or —
vad\_transcribe.py       VAD-gated WhisperX transcription (more noise-robust)
    │
    ▼
json\_merge.py           (optional) Flatten diarized JSON → plain .txt
    │
    ▼
segment\_and\_score.py    Split sentences, filter instructions, find recall matches
    │
    ▼
scorer.py               Compute edit-distance RSR scores + compare transcription methods
```

\---

## File Reference

|File|Purpose|
|-|-|
|`audio\_merge.py`|Merge WAV files sharing a numeric prefix (e.g. 998\_Day1 + 998\_Day2 → 998\_merged)|
|`transcribe.py`|Batch WhisperX transcription, single-shot (no VAD)|
|`vad\_transcribe.py`|Batch WhisperX transcription with WebRTC VAD pre-filtering|
|`json\_merge.py`|Flatten diarized JSON (speaker → utterances) into plain .txt|
|`segment\_and\_score.py`|Sentence segmentation, instruction filtering, recall matching|
|`scorer.py`|A\*-based edit scoring + multi-source transcription comparison|

\---

## Setup

```bash
pip install pydub webrtcvad whisperx torch scipy numpy whisper-normalizer
# also requires ffmpeg: https://ffmpeg.org/download.html
```

A CUDA-capable GPU is required for WhisperX transcription steps.

\---

## Configuration

Each script has a clearly marked **Config** or **Entry point** section
at the bottom of the file. Edit the path constants there before running.
No command-line arguments are needed except for `audio\_merge.py`.

### audio\_merge.py

```bash
python audio\_merge.py --input /path/to/wavs --output /path/to/merged
python audio\_merge.py --sort day    # sort by Day number (default)
python audio\_merge.py --sort name   # sort alphabetically
```

### transcribe.py / vad\_transcribe.py

Edit `INPUT\_DIR` and `OUTPUT\_DIR` near the bottom of each file, then:

```bash
python transcribe.py
python vad\_transcribe.py
```

**When to use which:**

* `transcribe.py` — faster; works well on clean recordings.
* `vad\_transcribe.py` — slower; better on recordings with long silences
or background noise, as silence is stripped before Whisper sees the audio.

### json\_merge.py

Edit `INPUT\_DIR` and `OUTPUT\_DIR`, then:

```bash
python json\_merge.py
```

Only needed if your transcription pipeline outputs diarized JSON
(speaker-labelled) instead of plain text.

### segment\_and\_score.py

Edit `INPUT\_DIR`, `OUTPUT\_JSON`, `THRESHOLD`, and optionally
`EXTRA\_BLACKLIST` / `WHITELIST` at the top of the file, then:

```bash
python segment\_and\_score.py
```

Key parameters:

* `THRESHOLD` (default 0.70): minimum word-overlap similarity to count as a match.
* `MIN\_WORDS` (default 3): sentences shorter than this are ignored.
* `EXTRA\_BLACKLIST`: additional experimenter phrases to filter out.
* `WHITELIST`: sentences that look like instructions but should be kept.

### scorer.py

Edit `INPUT\_FILE` and `OUTPUT\_FILE` near the bottom, then:

```bash
python scorer.py
```

To compare two transcription sources (VAD vs. single-shot), uncomment
and fill in the `process\_matches` example block at the bottom of the file.

\---

## Output formats

**segment\_and\_score.py** → JSON:

```json
{
  "participant\_001.txt": \[
    { "gt": "...", "participant": "...", "similarity": 0.85 },
    ...
  ]
}
```

**scorer.py** → JSON:

```json
{
  "participant\_001.txt": {
    "Final Score": 14,
    "Sentences": \[
      {
        "id": "1",
        "Ground Truth Sentence": "...",
        "Sentence": "...",
        "Errors": 1,
        "Score": 1,
        "Edit Script": { "Insertions": \[], "Deletions": \[...], ... }
      }
    ]
  }
}
```

\---

## Notes \& Known Limitations

* The instruction filter in `segment\_and\_score.py` uses heuristics tuned for
this specific task. Add experimenter-specific phrases to `EXTRA\_BLACKLIST`
and protect ambiguous targets via `WHITELIST`.
* Temporary files (`temp\_input.wav`, `temp\_chunk.wav`) are written to the
current working directory during `vad\_transcribe.py` and are not cleaned up
automatically. Safe to delete after a run.

