"""
scorer.py
=========
RSR (Recalling Sentence Recall) scoring pipeline.

Takes a JSON file of matched sentence pairs (ground-truth + participant
response) produced by segment_and_score.py and computes a per-sentence
edit-distance score plus a total score per participant file.

Scoring logic:
    - Normalize both strings (British→American spelling, Whisper quirks).
    - Run an A* minimal edit search (insert / delete / substitute / swap).
    - Map error count → points: 0 errors = 2 pts, 1–3 errors = 1 pt, ≥4 = 0.
    - Sum points across all sentences → final score per file.

Additionally, process_matches() compares two result JSON files (e.g.
VAD-transcribed vs. single-shot transcribed) and selects the better
transcription per segment.

Requirements:
    pip install scipy numpy whisper-normalizer

Usage:
    Edit the path constants at the bottom of this file, then run:
        python scorer.py
"""

import difflib
import heapq
import json
import re

import numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from whisper_normalizer.english import EnglishTextNormalizer


# ---------------------------------------------------------------------------
# Similarity helpers
# ---------------------------------------------------------------------------

def compute_similarity(gt: str, response: str) -> float:
    """Character-level SequenceMatcher ratio between two strings.

    Args:
        gt:       Ground-truth sentence.
        response: Participant response sentence.

    Returns:
        Float in [0.0, 1.0]. Returns 0.0 if response is empty.
    """
    return difflib.SequenceMatcher(None, gt, response).ratio() if response else 0.0


# ---------------------------------------------------------------------------
# Optimal GT↔response mapping
# ---------------------------------------------------------------------------

def map_entries_to_gt(
    entries: list[dict],
    ground_truth: list[str],
    min_similarity: float = 0.75,
) -> dict[str, tuple[str, float]]:
    """Globally optimal mapping between participant responses and ground-truth sentences.

    Uses the Hungarian algorithm (linear_sum_assignment) to find the
    assignment that maximises total similarity, then applies two
    post-processing heuristics:

        1. Low-similarity pairs are discarded (< min_similarity).
        2. When multiple GTs map to the same response (conflicting pairs
           such as "Minnie is cleaning" vs "Minnie is not cleaning"),
           only the highest-scoring GT is kept — unless the second
           candidate clearly refers to a different participant utterance.

    Args:
        entries:        List of match dicts with at least a "participant" key.
        ground_truth:   Ordered list of ground-truth sentence strings.
        min_similarity: Minimum similarity required to accept a mapping.

    Returns:
        Dict mapping gt_sentence → (participant_sentence, similarity_score).
    """
    if not entries or not ground_truth:
        return {}

    n, m       = len(entries), len(ground_truth)
    sim_matrix = np.zeros((n, m))

    for i, entry in enumerate(entries):
        for j, gt in enumerate(ground_truth):
            sim_matrix[i, j] = difflib.SequenceMatcher(
                None, gt, entry["participant"]
            ).ratio()

    sim_matrix[sim_matrix < min_similarity] = 0.0
    row_ind, col_ind = linear_sum_assignment(1 - sim_matrix)

    # Collect raw mappings above threshold
    mapping_raw = [
        {
            "gt":          ground_truth[j],
            "participant": entries[i]["participant"],
            "similarity":  sim_matrix[i, j],
        }
        for i, j in zip(row_ind, col_ind)
        if sim_matrix[i, j] >= min_similarity
    ]

    # Group by participant response and resolve conflicts
    response_groups: dict[str, list[dict]] = {}
    for m in mapping_raw:
        response_groups.setdefault(m["participant"], []).append(m)

    final_mapping: dict[str, tuple[str, float]] = {}
    for resp, group in response_groups.items():
        group.sort(key=lambda x: x["similarity"], reverse=True)
        top = group[0]
        final_mapping[top["gt"]] = (resp, top["similarity"])

        # Allow a second match only when the participant text is clearly distinct
        for g in group[1:]:
            if g["participant"].strip().lower() != top["participant"].strip().lower():
                final_mapping[g["gt"]] = (g["participant"], g["similarity"])
                break

    return final_mapping


# ---------------------------------------------------------------------------
# Multi-file comparison
# ---------------------------------------------------------------------------

def process_matches(
    ground_truth: list[str],
    file1: str | Path,
    file2: str | Path,
    best_out: str | Path,
    worst_out: str | Path,
) -> None:
    """Compare two match JSON files and write best/worst transcription per segment.

    For each segment and each GT sentence, whichever source file achieves
    higher similarity is written to best_out; the other to worst_out.

    This is typically used to compare:
        - file1: results from single-shot WhisperX (transcribe.py)
        - file2: results from VAD-gated WhisperX (vad_transcribe.py)

    Args:
        ground_truth: Ordered list of GT sentence strings (used for mapping).
        file1:        Path to first match JSON (e.g. single-shot results).
        file2:        Path to second match JSON (e.g. VAD results).
        best_out:     Path to write the best-per-segment JSON.
        worst_out:    Path to write the worst-per-segment JSON.
    """
    with open(file1) as f:
        data1 = json.load(f)
    with open(file2) as f:
        data2 = json.load(f)

    all_segments = set(data1.keys()) | set(data2.keys())
    best_output  = {}
    worst_output = {}

    for seg in all_segments:
        mapped1 = map_entries_to_gt(data1.get(seg, []), ground_truth)
        mapped2 = map_entries_to_gt(data2.get(seg, []), ground_truth)

        seg_best  = []
        seg_worst = []

        for gt in set(mapped1) | set(mapped2):
            part1, sim1 = mapped1.get(gt, (None, 0.0))
            part2, sim2 = mapped2.get(gt, (None, 0.0))

            if sim1 >= sim2:
                seg_best.append( {"gt": gt, "participant": part1, "taken": "whisperx single shot"})
                seg_worst.append({"gt": gt, "participant": part2, "taken": "whisperx vad"})
            else:
                seg_best.append( {"gt": gt, "participant": part2, "taken": "whisperx vad"})
                seg_worst.append({"gt": gt, "participant": part1, "taken": "whisperx single shot"})

        if seg_best:
            best_output[seg]  = seg_best
        if seg_worst:
            worst_output[seg] = seg_worst

    with open(best_out, "w") as f:
        json.dump(best_output, f, indent=2)
    with open(worst_out, "w") as f:
        json.dump(worst_output, f, indent=2)

    print(f"✅ Done! Saved {best_out} and {worst_out}")


# ---------------------------------------------------------------------------
# A* minimal edit search
# ---------------------------------------------------------------------------

def score_rsr_errors(
    response: list[str],
    ground_truth: list[str],
    max_expansions: int = 5000,
) -> dict:
    """Find the minimal edit script transforming response into ground_truth.

    Supports four edit operations (each costs 1):
        insert, delete, substitute, swap (adjacent or non-adjacent).

    Uses A* search with a simple heuristic. If the search exceeds
    max_expansions, a fallback is returned that treats the entire
    response as deleted and the entire GT as inserted.

    Args:
        response:        Participant sentence as a list of words.
        ground_truth:    GT sentence as a list of words.
        max_expansions:  Maximum A* nodes to expand before fallback.

    Returns:
        Dict with keys:
            "Insertions":    list of (position, token) tuples
            "Deletions":     list of (position, token) tuples
            "Substitutions": list of (position, old_token, new_token) tuples
            "Swaps":         list of (i, j, word_i, word_j) tuples
            "fallback":      True if the search hit the expansion limit
    """
    goal  = tuple(ground_truth)
    start = tuple(response)

    def h(state: tuple) -> int:
        """Admissible heuristic: mismatched + length-difference."""
        return sum(1 for a, b in zip(state, goal) if a != b) + abs(len(state) - len(goal))

    open_set    = [(h(start), 0, start)]
    parent      = {start: None}
    parent_op   = {start: None}
    cost_so_far = {start: 0}
    expansions  = 0

    while open_set:
        _, g, state = heapq.heappop(open_set)
        expansions += 1

        if expansions > max_expansions:
            break

        if state == goal:
            # Reconstruct operation path
            ops = []
            cur = state
            while parent_op[cur] is not None:
                ops.append(parent_op[cur])
                cur = parent[cur]
            ops.reverse()

            out: dict = {
                "Insertions":    [],
                "Deletions":     [],
                "Substitutions": [],
                "Swaps":         [],
                "fallback":      False,
            }
            for op in ops:
                typ = op[0]
                if   typ == "insert":     out["Insertions"].append((op[1], op[2]))
                elif typ == "delete":     out["Deletions"].append((op[1], op[2]))
                elif typ == "substitute": out["Substitutions"].append((op[1], op[2], op[3]))
                elif typ == "swap":       out["Swaps"].append((op[1], op[2], op[3], op[4]))
            return out

        L = len(state)

        def push(neigh: tuple, op: tuple) -> None:
            new_cost = g + 1
            if new_cost < cost_so_far.get(neigh, float("inf")):
                cost_so_far[neigh] = new_cost
                parent[neigh]      = state
                parent_op[neigh]   = op
                heapq.heappush(open_set, (new_cost + h(neigh), new_cost, neigh))

        # Swap any two positions
        for i in range(L):
            for j in range(i + 1, L):
                new    = list(state)
                new[i], new[j] = new[j], new[i]
                push(tuple(new), ("swap", i, j, state[i], state[j]))

        # Insert any goal token at any position
        for i in range(L + 1):
            for tok in set(goal):
                push(state[:i] + (tok,) + state[i:], ("insert", i, tok))

        # Delete any token
        for i in range(L):
            push(state[:i] + state[i + 1:], ("delete", i, state[i]))

        # Substitute any token with any goal token
        for i in range(L):
            for tok in set(goal):
                if state[i] != tok:
                    push(state[:i] + (tok,) + state[i + 1:], ("substitute", i, state[i], tok))

    # Fallback: treat as completely wrong
    return {
        "Insertions":    [(i, w) for i, w in enumerate(ground_truth)],
        "Deletions":     [(i, w) for i, w in enumerate(response)],
        "Substitutions": [],
        "Swaps":         [],
        "fallback":      True,
    }


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_rsr(error_counts: list[int]) -> int:
    """Convert a list of error counts into a raw RSR score.

    Scoring per sentence:
        0 errors  → 2 points
        1–3 errors → 1 point
        ≥4 errors  → 0 points

    Args:
        error_counts: List of integer error counts, one per sentence.

    Returns:
        Total integer score.
    """
    total = 0
    for count in error_counts:
        if count == 0:
            total += 2
        elif count < 4:
            total += 1
    return total


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

_BRITISH_TO_AMERICAN = {
    "mum": "mom", "theatre": "theater", "favourite": "favorite",
    "colour": "color", "honour": "honor", "realise": "realize",
    "organise": "organize", "apologise": "apologize", "analyse": "analyze",
    "defence": "defense", "licence": "license", "travelling": "traveling",
    "cancelled": "canceled", "labour": "labor", "tyre": "tire",
    "grey": "gray", "dialogue": "dialog", "cheque": "check",
}
_BRITISH_PATTERN = re.compile(
    r"\b(" + "|".join(_BRITISH_TO_AMERICAN.keys()) + r")\b"
)
_english_normalizer = EnglishTextNormalizer()


def normalize(text: str) -> str:
    """Normalize text for RSR scoring.

    Applies WhisperX's EnglishTextNormalizer (handles numbers, punctuation,
    filler) then converts British spellings to American equivalents.

    Args:
        text: Raw sentence string.

    Returns:
        Normalized string ready for word-level comparison.
    """
    text = _english_normalizer(text)
    return _BRITISH_PATTERN.sub(lambda m: _BRITISH_TO_AMERICAN[m.group(0)], text)


# ---------------------------------------------------------------------------
# Main processing loop
# ---------------------------------------------------------------------------

def process_json(input_file: str | Path, output_file: str | Path) -> None:
    """Score all sentence pairs in a match JSON file and write results.

    Reads the output of segment_and_score.py (or process_matches),
    computes per-sentence edit scripts and scores, then writes a scored
    JSON with the structure:

        {
          "<filename>": {
            "Final Score": <int>,
            "Sentences": [
              {
                "id": "1",
                "Ground Truth Sentence": "...",
                "Sentence": "...",
                "Errors": <int>,
                "Score": <int>,
                "Edit Script": { "Insertions": [...], ... }
              },
              ...
            ]
          },
          ...
        }

    Args:
        input_file:  Path to the input match JSON (gt + participant pairs).
        output_file: Path to write the scored output JSON.
    """
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    result: dict = {}

    for file_name, entries in data.items():
        result[file_name] = {}
        sentences_list    = []
        total_score       = 0

        for idx, entry in enumerate(entries, start=1):
            gt_norm   = normalize(entry["gt"])
            resp_norm = normalize(entry["participant"])
            gt_words  = gt_norm.split()
            resp_words = resp_norm.split()

            print(f"\n→ {file_name} | Sentence {idx}")
            print(f"   GT:       {gt_norm}")
            print(f"   Response: {resp_norm}")

            edits       = score_rsr_errors(resp_words, gt_words)
            error_count = sum(len(v) for k, v in edits.items() if k != "fallback")
            score       = score_rsr([error_count])

            if edits.get("fallback"):
                print("   ⚠️  Fallback triggered (too dissimilar or long)")

            print(f"   Errors: {error_count}  Score: {score}")

            sentences_list.append({
                "id":                     str(idx),
                "Ground Truth Sentence":  gt_norm,
                "Sentence":               resp_norm,
                "Errors":                 error_count,
                "Score":                  score,
                "Edit Script":            edits,
            })
            total_score += score

        result[file_name]["Final Score"] = total_score
        result[file_name]["Sentences"]   = sentences_list

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)

    print(f"\n✅ Scored results saved to {output_file}")


# ---------------------------------------------------------------------------
# Entry point — edit paths below before running
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    INPUT_FILE  = "/path/to/participant_responses.json"
    OUTPUT_FILE = "/path/to/scored_results.json"

    process_json(INPUT_FILE, OUTPUT_FILE)


# ---------------------------------------------------------------------------
# Example: comparing two transcription sources (uncomment to use)
# ---------------------------------------------------------------------------
#
# GROUND_TRUTH = [
#     "Today, Big Bird is driving to the new store downtown.",
#     "Mickey is kicking a red ball at school today.",
#     # ... add all target sentences here
# ]
#
# process_matches(
#     ground_truth = GROUND_TRUTH,
#     file1        = Path("/path/to/results_single_shot.json"),
#     file2        = Path("/path/to/results_vad.json"),
#     best_out     = Path("/path/to/best_matches.json"),
#     worst_out    = Path("/path/to/worst_matches.json"),
# )
