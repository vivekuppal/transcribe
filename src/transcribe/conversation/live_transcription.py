"""Live transcription reconciliation for rolling audio windows."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import unicodedata

from transcribe.stt.transcription_result import TranscriptSegment, TranscriptionHypothesis


DEFAULT_WINDOW_SECONDS = 30
DEFAULT_MUTABLE_TAIL_SECONDS = 5
DEFAULT_COMMIT_SECONDS = 10
DEFAULT_STABILITY_PASSES = 2

# Scripts that are written without spaces between words. Each character counts as a word.
_NO_SPACE_SCRIPTS = (
    "\u0e00-\u0eff"               # Thai, Lao
    "\u1000-\u109f\u1780-\u17ff"  # Burmese, Khmer
    "\u3040-\u30ff"               # Japanese kana
    "\u3400-\u9fff\uf900-\ufaff"  # Chinese characters
)
_TOKEN = re.compile(f"[{_NO_SPACE_SCRIPTS}]|[^\\s{_NO_SPACE_SCRIPTS}]+")


@dataclass
class LiveTranscriptUpdate:
    """Conversation update produced from a live transcription hypothesis."""

    text: str
    update_previous: bool
    changed: bool


@dataclass
class _SpeakerTranscriptState:
    committed_text: str = ""        # start of the row that cannot change, its audio is gone
    open_start_seconds: float | None = None     # where the audio of current_text starts
    current_text: str = ""          # rest of the row
    finalized_text: str = ""
    last_hypothesis_text: str = ""
    stability_count: int = 0


class LiveTranscriptManager:
    """Maintain stable live transcript text across overlapping STT windows."""

    def __init__(self, config: dict):
        general = config.get("General", {})
        self.mutable_tail_seconds = float(
            general.get("live_transcription_mutable_tail_seconds", DEFAULT_MUTABLE_TAIL_SECONDS)
        )
        self.stability_passes = int(
            general.get("live_transcription_stability_passes", DEFAULT_STABILITY_PASSES)
        )
        self._states: dict[str, _SpeakerTranscriptState] = {}

    def clear(self):
        """Clear all live transcript reconciliation state."""
        self._states.clear()

    def process_hypothesis(
        self,
        speaker: str,
        hypothesis: TranscriptionHypothesis,
        new_phrase: bool,
    ) -> LiveTranscriptUpdate:
        """Merge a provider hypothesis into the speaker's current transcript."""
        state = self._states.setdefault(speaker, _SpeakerTranscriptState())
        hypothesis_text = self._clean_text(hypothesis.text)
        if not hypothesis_text:
            return LiveTranscriptUpdate(text=state.committed_text + state.current_text,
                                        update_previous=True, changed=False)

        if new_phrase:
            state.committed_text = ""
            state.open_start_seconds = hypothesis.audio_start_seconds
            state.current_text = hypothesis_text
            state.finalized_text = self._finalized_prefix(hypothesis)
            state.last_hypothesis_text = hypothesis_text
            state.stability_count = 1
            return LiveTranscriptUpdate(text=state.current_text, update_previous=False, changed=True)

        if hypothesis.audio_start_seconds == state.open_start_seconds:
            # Same audio as before, and more. This reading replaces the previous one.
            state.finalized_text = ""
            protected_text = hypothesis_text
        else:
            merged_text = self._merge_text(state.current_text, hypothesis_text)
            protected_text = self._protect_finalized_prefix(state.finalized_text, merged_text)
        changed = protected_text != state.current_text

        if hypothesis_text == state.last_hypothesis_text:
            state.stability_count += 1
        else:
            state.stability_count = 1

        state.current_text = protected_text
        state.finalized_text = self._merge_text(
            state.finalized_text,
            self._finalized_prefix(hypothesis),
        )
        state.last_hypothesis_text = hypothesis_text
        return LiveTranscriptUpdate(text=state.committed_text + state.current_text,
                                    update_previous=True, changed=changed)

    def finished_segments(self, hypothesis: TranscriptionHypothesis) -> list[TranscriptSegment]:
        """Segments that are old enough that more audio will not change them."""
        cutoff = hypothesis.audio_end_seconds - self.mutable_tail_seconds
        return [segment for segment in hypothesis.segments if segment.end_seconds <= cutoff]

    def commit(self, speaker: str, open_text: str, open_start_seconds: float) -> bool:
        """Fix the text of the row, except for open_text at its end.
        Args:
          speaker: Person whose row it is
          open_text: Text that later hypotheses can still change
          open_start_seconds: Where the audio of open_text starts. Later hypotheses start there.
        Returns False, and changes nothing, if the row does not end with open_text.
        """
        state = self._states.get(speaker)
        open_letters = self._letters(open_text)
        if state is None or not open_letters:
            return False
        text = state.current_text
        if not self._letters(text).endswith(open_letters):
            return False

        # Segments and the row can differ in spaces and punctuation, so count letters.
        cut = len(text)
        remaining = len(open_letters)
        while remaining:
            cut -= 1
            remaining -= len(self._letters(text[cut]))
        # Opening punctuation, such as a quote, belongs to the open text.
        while cut and unicodedata.category(text[cut - 1]) in ("Ps", "Pi"):
            cut -= 1
        word_start = text.rfind(" ", 0, cut) + 1
        if not self._letters(text[word_start:cut]):
            cut = word_start

        state.committed_text += text[:cut]
        state.current_text = text[cut:]
        state.open_start_seconds = open_start_seconds
        state.finalized_text = ""
        return True

    def _finalized_prefix(self, hypothesis: TranscriptionHypothesis) -> str:
        return self._clean_text(" ".join(segment.text for segment in self.finished_segments(hypothesis)))

    @classmethod
    def _protect_finalized_prefix(cls, finalized_text: str, candidate_text: str) -> str:
        finalized_text = cls._clean_text(finalized_text)
        candidate_text = cls._clean_text(candidate_text)
        if not finalized_text or candidate_text.startswith(finalized_text):
            return candidate_text
        return cls._merge_text(finalized_text, candidate_text)

    @classmethod
    def _merge_text(cls, existing_text: str, hypothesis_text: str) -> str:
        existing_text = cls._clean_text(existing_text)
        hypothesis_text = cls._clean_text(hypothesis_text)
        if not existing_text:
            return hypothesis_text
        if not hypothesis_text:
            return existing_text
        if existing_text == hypothesis_text:
            return existing_text
        if hypothesis_text.startswith(existing_text):
            return hypothesis_text
        if existing_text.endswith(hypothesis_text):
            return existing_text

        hypothesis_tokens = list(_TOKEN.finditer(hypothesis_text))
        overlap = cls._token_overlap(_TOKEN.findall(existing_text), [token.group() for token in hypothesis_tokens])
        # The rolling window merge can match an earlier occurrence of a repeated phrase, and drop the
        # text after it. So an overlap at the end goes first, unless it is one word or character,
        # which can be a coincidence.
        if overlap < 2:
            rolling_window_merge = cls._merge_rolling_window(existing_text, hypothesis_text)
            if rolling_window_merge:
                return rolling_window_merge
        if overlap:
            return existing_text + hypothesis_text[hypothesis_tokens[overlap - 1].end():]

        similarity = SequenceMatcher(
            None,
            cls._normalize_for_match(existing_text),
            cls._normalize_for_match(hypothesis_text),
        ).ratio()
        if similarity >= 0.72:
            return hypothesis_text
        return f"{existing_text} {hypothesis_text}".strip()

    @classmethod
    def _merge_rolling_window(cls, existing_text: str, hypothesis_text: str) -> str:
        """Replace an overlapping rolling-window region instead of appending it."""
        existing_tokens = list(_TOKEN.finditer(existing_text))
        hypothesis_tokens = list(_TOKEN.finditer(hypothesis_text))
        if not existing_tokens or not hypothesis_tokens:
            return ""

        matcher = SequenceMatcher(
            None,
            [cls._normalize_for_match(token.group()) for token in existing_tokens],
            [cls._normalize_for_match(token.group()) for token in hypothesis_tokens],
            autojunk=False,
        )
        best_match = max(matcher.get_matching_blocks(), key=lambda match: match.size)
        if best_match.size == 0:
            return ""

        hypothesis_coverage = best_match.size / len(hypothesis_tokens)
        existing_coverage = best_match.size / len(existing_tokens)
        has_substantial_overlap = best_match.size >= 5 and (
            hypothesis_coverage >= 0.35 or existing_coverage >= 0.35
        )
        if not has_substantial_overlap:
            return ""

        return existing_text[:existing_tokens[best_match.a].start()] + \
            hypothesis_text[hypothesis_tokens[best_match.b].start():]

    @staticmethod
    def _token_overlap(existing_tokens: list[str], hypothesis_tokens: list[str]) -> int:
        max_overlap = min(len(existing_tokens), len(hypothesis_tokens))
        for length in range(max_overlap, 0, -1):
            left = LiveTranscriptManager._normalize_for_match(" ".join(existing_tokens[-length:]))
            right = LiveTranscriptManager._normalize_for_match(" ".join(hypothesis_tokens[:length]))
            if left and left == right:
                return length
        return 0

    @staticmethod
    def _clean_text(text: str) -> str:
        return re.sub(r"\s+", " ", str(text or "")).strip()

    @staticmethod
    def _normalize_for_match(text: str) -> str:
        """Words in lower case, without punctuation. Keeps the letters of every script."""
        return " ".join("".join(
            char if LiveTranscriptManager._is_letter(char) else " " for char in text.lower()).split())

    @staticmethod
    def _is_letter(char: str) -> bool:
        # Vowel signs of scripts such as Hindi are marks (M). Persian words can contain U+200C.
        return char.isalnum() or char == "\u200c" or unicodedata.category(char).startswith("M")

    @classmethod
    def _letters(cls, text: str) -> str:
        return "".join(char for char in text.lower() if cls._is_letter(char))
