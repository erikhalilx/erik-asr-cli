import math
import unicodedata

from .errors import CliError


def lexical(text):
    return [(index, char) for index, char in enumerate(text)
            if unicodedata.category(char)[0] in "LMN"]


def align_text(text, units, offset, duration):
    """Keep transcript punctuation and spacing, using only aligner-supplied timings."""
    chars = lexical(text)
    cursor = 0
    previous_start = previous_end = 0.0
    pieces, words = [], []
    for unit in units:
        expected = "".join(char for _, char in lexical(unit.text))
        if not expected:
            continue
        stop = cursor + len(expected)
        selected = chars[cursor:stop]
        actual = "".join(char for _, char in selected)
        if not selected or actual.casefold() != expected.casefold():
            raise CliError("ALIGNMENT_UNAVAILABLE", "Aligner text does not match the transcript")
        start, end = float(unit.start_time), float(unit.end_time)
        if not all(map(math.isfinite, (start, end))) or start < -.05 or end > duration + .1:
            raise CliError("ALIGNMENT_UNAVAILABLE", "Aligner returned timings outside the audio")
        start, end = max(0, start), min(duration, end)
        if end < start or start < previous_start or end < previous_end:
            raise CliError("ALIGNMENT_UNAVAILABLE", "Aligner returned unordered timings")
        left = chars[cursor][0] if cursor else 0
        right = chars[stop][0] if stop < len(chars) else len(text)
        piece = text[left:right]
        pieces.append(piece)
        words.append({"word": piece.strip(), "startSec": offset + start, "endSec": offset + end})
        cursor = stop
        previous_start, previous_end = start, end
    if not words or cursor != len(chars):
        raise CliError("ALIGNMENT_UNAVAILABLE", "Aligner did not cover the transcript")
    phrases = []
    first = 0
    for index, word in enumerate(words):
        last = index + 1 == len(words)
        pause = not last and words[index + 1]["startSec"] - word["endSec"] >= .4
        if last or pause or word["word"].rstrip('”’"」』）)]').endswith(tuple("。！？.!?")):
            phrases.append({"text": "".join(pieces[first:index + 1]).strip(),
                            "startSec": words[first]["startSec"], "endSec": word["endSec"]})
            first = index + 1
    return phrases, words
