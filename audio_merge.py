"""
audio_merge.py
==============
Merges WAV files that share the same numeric prefix into a single file.

Example:
    998_Form3_Day1.wav + 998_Form3_Day2.wav + 998_Form3_Day3.wav
    → 998_merged.wav

Requirements:
    pip install pydub
    ffmpeg must also be installed:
        macOS:   brew install ffmpeg
        Ubuntu:  sudo apt install ffmpeg
        Windows: https://ffmpeg.org/download.html

Usage:
    python audio_merge.py                             # uses current directory
    python audio_merge.py --input /path/to/wavs       # specify input folder
    python audio_merge.py --input ./wavs --output ./merged
    python audio_merge.py --sort day                  # sort by Day number (default)
    python audio_merge.py --sort name                 # sort alphabetically
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

try:
    from pydub import AudioSegment
except ImportError:
    raise SystemExit(
        "pydub is not installed. Run:  pip install pydub\n"
        "You also need ffmpeg: https://ffmpeg.org/download.html"
    )


def extract_prefix(filename: str) -> str | None:
    """Return the leading numeric ID from a filename.

    Example:
        '998_Form3_Day2.wav' → '998'
        'notes.wav'          → None
    """
    match = re.match(r"^(\d+)", filename)
    return match.group(1) if match else None


def extract_day(filename: str) -> int:
    """Return the Day number from a filename for sorting purposes.

    Example:
        '998_Form3_Day2.wav' → 2
        'other_file.wav'     → 0  (fallback)
    """
    match = re.search(r"[Dd]ay(\d+)", filename)
    return int(match.group(1)) if match else 0


def merge_group(files: list[Path], output_path: Path, sort_by: str = "day") -> None:
    """Concatenate a list of WAV files and save the result to output_path.

    Args:
        files:       List of WAV file paths belonging to the same prefix group.
        output_path: Destination path for the merged WAV file.
        sort_by:     'day'  — sort by Day number extracted from filename (default).
                     'name' — sort alphabetically by filename.
    """
    if sort_by == "day":
        files = sorted(files, key=lambda f: extract_day(f.name))
    else:
        files = sorted(files, key=lambda f: f.name)

    print(f"\nMerging {len(files)} file(s) → {output_path.name}")
    for f in files:
        print(f"  + {f.name}")

    combined = AudioSegment.empty()
    for f in files:
        combined += AudioSegment.from_wav(f)

    combined.export(output_path, format="wav")
    duration_sec = len(combined) / 1000
    print(f"  ✓ Saved {output_path.name}  ({duration_sec:.1f}s, {output_path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge WAV files by numeric prefix.")
    parser.add_argument("--input",  "-i", default=".",    help="Folder containing WAV files (default: current dir)")
    parser.add_argument("--output", "-o", default=None,   help="Folder for merged output (default: same as input)")
    parser.add_argument("--sort",   "-s", default="day",  choices=["day", "name"],
                        help="Sort files by Day number ('day') or alphabetically ('name') before merging")
    args = parser.parse_args()

    input_dir  = Path(args.input).resolve()
    output_dir = Path(args.output).resolve() if args.output else input_dir

    if not input_dir.is_dir():
        raise SystemExit(f"Input folder not found: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Group WAV files by their numeric prefix
    groups: dict[str, list[Path]] = defaultdict(list)
    for wav in sorted(input_dir.glob("*.wav")):
        prefix = extract_prefix(wav.name)
        if prefix:
            groups[prefix].append(wav)
        else:
            print(f"Skipping (no numeric prefix): {wav.name}")

    if not groups:
        print("No WAV files with a numeric prefix found.")
        return

    merged_count  = 0
    skipped_count = 0

    for prefix, files in sorted(groups.items()):
        if len(files) == 1:
            print(f"\nSkipping {prefix} — only one file ({files[0].name}), nothing to merge.")
            skipped_count += 1
            continue

        output_path = output_dir / f"{prefix}_merged.wav"
        merge_group(files, output_path, sort_by=args.sort)
        merged_count += 1

    print(f"\nDone. Merged {merged_count} group(s), skipped {skipped_count} single-file group(s).")
    print(f"Output folder: {output_dir}")


if __name__ == "__main__":
    main()
