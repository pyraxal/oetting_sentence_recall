"""
json_merge.py
=============
Converts diarized JSON transcripts into plain .txt files by merging all
speaker utterances into a single unlabelled text block.

Input JSON format (from a diarization pipeline):
    {
        "SPEAKER_00": ["utterance one.", "utterance two."],
        "SPEAKER_01": ["utterance three."],
        ...
    }

Output .txt format:
    utterance one. utterance two. utterance three.

Speaker labels and ordering within the JSON are discarded; all utterances
are flattened and joined with a single space.

Requirements:
    No external dependencies.

Usage:
    Edit INPUT_DIR and OUTPUT_DIR at the bottom of this file, then run:
        python json_merge.py
"""

import json
import os


# ---------------------------------------------------------------------------
# Config — edit before running
# ---------------------------------------------------------------------------

INPUT_DIR  = "/path/to/diarized_json"        # directory of diarized .json files
OUTPUT_DIR = "/path/to/merged_transcripts"   # where plain .txt files will be written


# ---------------------------------------------------------------------------
# Core conversion
# ---------------------------------------------------------------------------

def merge_diarized_json(input_path: str, output_path: str) -> None:
    """Merge all speaker utterances from a diarized JSON file into a single .txt.

    Args:
        input_path:  Path to a diarized JSON file (speaker → list of lines).
        output_path: Path to write the merged plain-text transcript.
    """
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    merged_text = " ".join(
        line.strip()
        for lines in data.values()
        for line in lines
    )

    with open(output_path, "w", encoding="utf-8") as out:
        out.write(merged_text)


def process_directory(input_dir: str, output_dir: str) -> None:
    """Batch-convert all .json files in input_dir to merged .txt files.

    Output files share the same stem as their source JSON
    (e.g. 998_merged.json → 998_merged.txt).

    Args:
        input_dir:  Directory containing diarized .json transcript files.
        output_dir: Directory where merged .txt files will be written.
                    Created automatically if it does not exist.
    """
    os.makedirs(output_dir, exist_ok=True)

    for filename in os.listdir(input_dir):
        if not filename.endswith(".json"):
            continue

        input_path  = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename.replace(".json", ".txt"))

        print(f"Processing: {filename}")
        merge_diarized_json(input_path, output_path)
        print(f"  Saved → {output_path}")

    print("\nAll transcripts processed.")


# ---------------------------------------------------------------------------
# Entry point — edit INPUT_DIR / OUTPUT_DIR at top before running
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    process_directory(INPUT_DIR, OUTPUT_DIR)
