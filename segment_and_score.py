"""
segment_and_score.py
====================
Splits raw transcripts into sentences, filters out experimenter speech
(instructions, filler, prompts), then finds participant sentence-recall
matches via word-overlap similarity.

Pipeline:
    1. Read raw .txt transcripts from INPUT_DIR.
    2. Split each transcript into sentences.
    3. Filter out instruction-like or filler sentences.
    4. For each cleaned sentence, compare it to all *earlier* sentences
       in the same file. High-similarity pairs (≥ THRESHOLD) are logged
       as recall matches (ground-truth → participant response).
    5. Write results to OUTPUT_JSON.

Configuration:
    Edit the constants in the "Config" section below, then run:
        python segment_and_score.py

Requirements:
    No external dependencies beyond the standard library.
"""

import json
import os
import re
from collections import Counter
from pathlib import PurePath


# ---------------------------------------------------------------------------
# Config — edit these before running
# ---------------------------------------------------------------------------

INPUT_DIR   = "/path/to/transcripts"          # directory of raw .txt transcripts
OUTPUT_JSON = "/path/to/results/output.json"  # where to write matched results
THRESHOLD   = 0.70   # minimum similarity score to count as a recall match
MIN_WORDS   = 3      # ignore sentences shorter than this


# Extra substrings that should always be treated as instructions.
# Add experimenter-specific phrases here, e.g. "and we'll do".
EXTRA_BLACKLIST: list[str] = []

# Sentences that look like instructions but should be kept (exact match).
WHITELIST: set[str] = {
    "which picture did he paint at home yesterday",
    "the monkey stroked the horse that the worm frightened",
    "who did the father cook the meal for today",
    "if the kids behave we will go in the garden",
}


# ---------------------------------------------------------------------------
# Normalization & similarity
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Lowercase, expand common contractions, and strip punctuation.

    Args:
        text: Raw sentence string.

    Returns:
        Normalized string suitable for word-level comparison.
    """
    if not text:
        return ""
    t = text.lower()
    for contraction, expansion in [
        ("can't",    "cannot"),
        ("couldn't", "could not"),
        ("won't",    "will not"),
        ("wouldn't", "would not"),
        ("i'm",      "i am"),
        ("i'd",      "i would"),
        ("i've",     "i have"),
        ("you're",   "you are"),
        ("we're",    "we are"),
    ]:
        t = t.replace(contraction, expansion)
    t = re.sub(r"[^\w\s]", "", t)
    return t.strip()


def sentence_similarity(sent1: str, sent2: str) -> float:
    """Compute word-overlap similarity (Jaccard-like) between two sentences.

    Specifically: |intersection| / max(|sent1_words|, |sent2_words|)
    where intersection is counted with multiplicity (bag-of-words).

    Args:
        sent1: First sentence (unnormalized; normalization is applied internally).
        sent2: Second sentence.

    Returns:
        Float in [0.0, 1.0].
    """
    w1 = Counter(normalize_text(sent1).split())
    w2 = Counter(normalize_text(sent2).split())
    common = sum((w1 & w2).values())
    denom  = max(len(w1), len(w2))
    return (common / denom) if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# Instruction / filler detection
# ---------------------------------------------------------------------------

INSTRUCTION_KEYWORDS = {
    "let's", "let us", "okay", "ok", "next", "try", "one more time",
    "repeat", "listen", "show", "picture", "avatar", "story", "task", "we'll",
    "we will", "we're", "we are", "can you", "can i", "i will", "i'm going",
    "thank you", "thanks", "are you ready", "next one", "great", "and we'll",
    "and we're", "we are going", "we will now",
}

QUESTION_WORDS = {"who", "what", "where", "which", "when", "why", "how"}
FILLER_WORDS   = {"uh", "um", "uhh", "uh-huh", "huh", "yeah", "yep", "nah", "oh", "hmm", "mm"}

# Rough verb list used by the looks_like_sentence heuristic
COMMON_VERBS = {
    "is", "are", "was", "were", "be", "being", "been",
    "do", "does", "did", "have", "has", "had",
    "will", "would", "can", "could", "should", "may", "might",
    # domain-specific lexical verbs (extend as needed)
    "paint", "cook", "go", "behave", "see", "eat", "read",
    "stroked", "frightened", "say", "tell", "make",
}


def is_filler(sentence: str) -> bool:
    """Return True if the sentence is entirely filler/backchannel words.

    Args:
        sentence: Raw sentence string.

    Returns:
        True if the sentence contains only filler content (e.g. "uh huh", "yeah").
    """
    words = normalize_text(sentence).split()
    if not words:
        return True
    if len(words) <= 2 and any(w in FILLER_WORDS for w in words):
        return True
    if all(w in FILLER_WORDS | {"okay", "great", "thank", "you"} for w in words):
        return True
    return False


def looks_like_sentence(s: str) -> bool:
    """Heuristic: return True if the normalized string looks like a real sentence.

    A real sentence is assumed to have at least one verb-like word AND
    at least one noun/pronoun-like word.

    Args:
        s: Already-normalized (lowercase, no punctuation) string.

    Returns:
        True if both a verb-ish and noun-ish word are present.
    """
    words = s.split()
    if len(words) < 3:
        return False
    has_verb  = any(w in COMMON_VERBS or w.endswith("ed") or w.endswith("ing") for w in words)
    has_noun  = any(
        w in {"i", "you", "he", "she", "it", "we", "they", "the", "a", "an", "this", "that"}
        or w[0].isalpha()
        for w in words
    )
    return has_verb and has_noun


def is_instruction(
    sentence: str,
    extra_blacklist: list[str] | None = None,
    whitelist: set[str] | None = None,
) -> bool:
    """Return True if a sentence should be discarded as experimenter speech.

    Decision order:
        1. Empty / filler → discard.
        2. In whitelist → keep.
        3. Starts with a question word → keep (genuine question from participant).
        4. Starts with "if" → keep (conditional sentence target).
        5. Passes the looks_like_sentence heuristic → keep.
        6. Matches a directive pattern or INSTRUCTION_KEYWORDS → discard.

    Args:
        sentence:        Raw sentence string.
        extra_blacklist: Additional substrings to treat as instructions.
        whitelist:       Sentences to always keep regardless of other rules.

    Returns:
        True if the sentence looks like experimenter speech and should be dropped.
    """
    if not sentence or not sentence.strip():
        return True
    if whitelist and sentence.strip() in whitelist:
        return False
    if is_filler(sentence):
        return True

    s = normalize_text(sentence)

    if s.split()[0] in QUESTION_WORDS:
        return False
    if s.startswith("if "):
        return False
    if looks_like_sentence(s):
        return False
    if re.match(r"^(let us|lets|let's|please|try|show|listen|repeat|look|okay|ok|now)\b", s):
        return True
    for kw in INSTRUCTION_KEYWORDS:
        if kw in s:
            return True
    if extra_blacklist:
        for kw in extra_blacklist:
            if kw.lower() in s:
                return True
    return False


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

def split_into_sentences(text: str, min_words: int = MIN_WORDS) -> list[str]:
    """Split a transcript block into individual sentences.

    Splits on sentence-ending punctuation (.!?) followed by whitespace,
    then drops sentences below the minimum word count.

    Args:
        text:      Raw multi-sentence transcript text.
        min_words: Minimum number of words required to keep a sentence.

    Returns:
        List of sentence strings, stripped of leading/trailing whitespace.
    """
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [
        s.strip()
        for s in sentences
        if s.strip() and len(s.split()) >= min_words
    ]


# ---------------------------------------------------------------------------
# Matching pipeline
# ---------------------------------------------------------------------------

def match_and_write(
    input_dir: str,
    output_json: str,
    threshold: float = THRESHOLD,
    min_words: int = MIN_WORDS,
    extra_blacklist: list[str] | None = None,
    whitelist: set[str] | None = None,
) -> dict:
    """Find sentence-recall matches across all transcript files and save to JSON.

    For each transcript:
        - Split and filter sentences.
        - Compare every sentence to all *earlier* sentences in the same file.
        - Record pairs where similarity ≥ threshold as recall matches.

    The underlying assumption is that a target sentence appears earlier in the
    recording (spoken by the experimenter) and a recall attempt appears later
    (spoken by the participant).

    Args:
        input_dir:       Directory of raw .txt transcript files.
        output_json:     Path to write the JSON results file.
        threshold:       Minimum similarity score to record a match.
        min_words:       Minimum sentence length (in words) to consider.
        extra_blacklist: Additional instruction keywords to filter out.
        whitelist:       Sentences to preserve regardless of filtering rules.

    Returns:
        Dict mapping filename → list of match dicts with keys:
            "gt"         — the earlier (ground-truth) sentence
            "participant"— the later (recall) sentence
            "similarity" — similarity score in [0.0, 1.0]
    """
    out = {}

    for fname in sorted(os.listdir(input_dir)):
        fp = PurePath(input_dir) / fname
        with open(fp, "r", encoding="utf-8") as f:
            raw = f.read()

        sentences = split_into_sentences(raw, min_words=min_words)

        # Filter instruction-like sentences, printing dropped ones for review
        cleaned = []
        for s in sentences:
            if is_instruction(s, extra_blacklist=extra_blacklist, whitelist=whitelist):
                print(f"[DROPPED] {s}")
            else:
                cleaned.append(s)

        # Map normalized text → index of first occurrence in cleaned list
        norm_to_first_pos: dict[str, int] = {}
        for pos, s in enumerate(cleaned):
            norm = normalize_text(s)
            if norm not in norm_to_first_pos:
                norm_to_first_pos[norm] = pos

        # Compare each sentence to all earlier ones
        simple_matches = []
        for p_pos, participant in enumerate(cleaned):
            for norm, ref_pos in norm_to_first_pos.items():
                if ref_pos >= p_pos:
                    continue   # only compare to sentences that came before
                ref_text = cleaned[ref_pos]
                score    = sentence_similarity(ref_text, participant)
                if score >= threshold:
                    simple_matches.append({
                        "gt":          ref_text,
                        "participant": participant,
                        "similarity":  round(min(score, 1.0), 3),
                    })

        out[fname] = simple_matches

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"\nSaved matches to: {output_json}")
    return out


# ---------------------------------------------------------------------------
# Entry point — edit INPUT_DIR / OUTPUT_JSON at top before running
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    match_and_write(
        INPUT_DIR,
        OUTPUT_JSON,
        threshold       = THRESHOLD,
        min_words       = MIN_WORDS,
        extra_blacklist = EXTRA_BLACKLIST,
        whitelist       = WHITELIST,
    )
