"""Adapt the Sherpa MFA words tier to source-preserving character timings."""
from pathlib import Path
from types import SimpleNamespace
import unicodedata

from .alignment import align_text
from .errors import CliError

MODEL_ID = "sherpa-align-zh"
MODEL_NAME = "zh-large-pinyin"
PROBE_TEXT = "不要问你的国家能为你做什么，而要问你能为你的国家做什么。"


def hanzi(text):
    chars = []
    for char in text:
        if unicodedata.name(char, "").startswith(("CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-")):
            chars.append(char)
        elif not char.isspace() and not unicodedata.category(char).startswith("P"):
            raise CliError("ALIGNMENT_UNAVAILABLE", "MFA requires Mandarin text without digits, Latin text or symbols",
                           reasonCode="UNSUPPORTED_TEXT")
    if not chars:
        raise CliError("ALIGNMENT_UNAVAILABLE", "MFA requires Mandarin text", reasonCode="UNSUPPORTED_TEXT")
    return "".join(chars)


class MandarinAligner:
    def __init__(self, sherpa, directory):
        root = Path(directory)
        lexicon = root / "lexicon.txt"
        with lexicon.open(encoding="utf-8") as lines:
            self.characters = {fields[0] for line in lines if (fields := line.split()) and len(fields[0]) == 1}
        config = sherpa.ForcedAlignerConfig()
        config.model_dir = str(root)
        config.lexicon = str(lexicon)
        self.engine = sherpa.ForcedAligner(config)

    def align(self, samples, rate, text, offset):
        source = hanzi(text)
        if set(source) - self.characters:
            raise CliError("ALIGNMENT_UNAVAILABLE", "Mandarin text contains characters outside the MFA lexicon",
                           reasonCode="UNSUPPORTED_TEXT")
        stream = self.engine.create_stream()
        stream.accept_waveform(rate, samples)
        result = self.engine.compute(stream, source)
        tier = next((tier for tier in result.tiers if tier.name == "words"), None)
        if tier is None:
            raise CliError("ALIGNMENT_UNAVAILABLE", "MFA returned no words tier")
        units = [SimpleNamespace(text=item.text, start_time=item.start, end_time=item.end)
                 for item in tier.intervals if item.text.strip()]
        if [unit.text for unit in units] != list(source):
            raise CliError("ALIGNMENT_UNAVAILABLE", "MFA words tier did not cover the transcript character by character")
        return align_text(text, units, offset, len(samples) / rate)
