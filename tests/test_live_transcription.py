"""Tests for live transcription reconciliation."""

import unittest

from transcribe.conversation.live_transcription import LiveTranscriptManager
from transcribe.stt.transcription_result import TranscriptSegment, TranscriptionHypothesis


def hypothesis(text, segments=None, start=0.0, end=10.0):
    return TranscriptionHypothesis(
        provider="test",
        text=text,
        segments=segments or [],
        audio_start_seconds=start,
        audio_end_seconds=end,
    )


class TestLiveTranscriptManager(unittest.TestCase):
    def setUp(self):
        self.manager = LiveTranscriptManager(
            {
                "General": {
                    "live_transcription_mutable_tail_seconds": 5,
                    "live_transcription_stability_passes": 2,
                }
            }
        )

    def test_overlapping_windows_do_not_duplicate_text(self):
        first = self.manager.process_hypothesis(
            "You",
            hypothesis("hello world"),
            new_phrase=True,
        )
        second = self.manager.process_hypothesis(
            "You",
            hypothesis("world again", start=5.0, end=12.0),
            new_phrase=False,
        )

        self.assertEqual(first.text, "hello world")
        self.assertFalse(first.update_previous)
        self.assertEqual(second.text, "hello world again")
        self.assertTrue(second.update_previous)

    def test_rolling_window_replaces_overlapping_region_with_minor_wording_changes(self):
        self.manager.process_hypothesis(
            "Speaker",
            hypothesis(
                "Which is a little bit annoying, but I'm gonna try to do a brutal cana rush anyway "
                "So normally what you do against Zerg is that you just kind of expand anyway"
            ),
            new_phrase=True,
        )

        update = self.manager.process_hypothesis(
            "Speaker",
            hypothesis(
                "Which is a little bit annoying, but I'm gonna try to do a brutal cana-rush anyway "
                "So normally what you do against Zerg is that you just kind of expand anyway, "
                "oh it's actually what never mind"
            ),
            new_phrase=False,
        )

        self.assertEqual(update.text.count("Which is a little bit annoying"), 1)
        self.assertIn("oh it's actually what never mind", update.text)

    def test_repeated_rolling_windows_do_not_grow_duplicate_blocks(self):
        windows = [
            "Which is a little bit annoying, but I'm gonna try to do a brutal cana rush anyway "
            "So normally what you do against Zerg is that you just kind of expand anyway",
            "Which is a little bit annoying, but I'm gonna try to do a brutal cana-rush anyway "
            "So normally what you do against Zerg is that you just kind of expand anyway, oh it's actually",
            "Which is a little bit annoying, but I'm gonna try to do a brutal canaverse anyway "
            "So normally what you do against Zerg is that you just kind of expand anyway, oh it's actually "
            "what never mind",
        ]

        update = None
        for index, text in enumerate(windows):
            update = self.manager.process_hypothesis(
                "Speaker",
                hypothesis(text),
                new_phrase=index == 0,
            )

        self.assertIsNotNone(update)
        self.assertEqual(update.text.count("Which is a little bit annoying"), 1)
        self.assertEqual(update.text.count("So normally what you do against Zerg"), 1)

    def test_mutable_tail_correction_updates_current_text(self):
        self.manager.process_hypothesis(
            "You",
            hypothesis("hello wrld"),
            new_phrase=True,
        )
        update = self.manager.process_hypothesis(
            "You",
            hypothesis("hello world"),
            new_phrase=False,
        )

        self.assertEqual(update.text, "hello world")
        self.assertTrue(update.update_previous)

    def test_finalized_text_is_not_rewritten_outside_mutable_tail(self):
        self.manager.process_hypothesis(
            "You",
            hypothesis(
                "first sentence second thought",
                segments=[
                    TranscriptSegment(0, 0.0, 3.0, "first sentence"),
                    TranscriptSegment(1, 6.0, 9.0, "second thought"),
                ],
                end=10.0,
            ),
            new_phrase=True,
        )
        update = self.manager.process_hypothesis(
            "You",
            hypothesis("changed sentence second thought", start=5.0, end=12.0),
            new_phrase=False,
        )

        self.assertTrue(update.text.startswith("first sentence"))
        self.assertNotIn("changed sentence changed sentence", update.text)

    def test_new_phrase_creates_new_conversation_row(self):
        self.manager.process_hypothesis(
            "Speaker",
            hypothesis("old phrase"),
            new_phrase=True,
        )
        update = self.manager.process_hypothesis(
            "Speaker",
            hypothesis("new phrase"),
            new_phrase=True,
        )

        self.assertEqual(update.text, "new phrase")
        self.assertFalse(update.update_previous)

    def test_speakers_have_independent_state(self):
        self.manager.process_hypothesis("You", hypothesis("hello world"), new_phrase=True)
        self.manager.process_hypothesis("Speaker", hypothesis("different start"), new_phrase=True)

        you_update = self.manager.process_hypothesis("You", hypothesis("world again", start=5.0), new_phrase=False)
        speaker_update = self.manager.process_hypothesis("Speaker", hypothesis("start here", start=5.0), new_phrase=False)

        self.assertEqual(you_update.text, "hello world again")
        self.assertEqual(speaker_update.text, "different start here")

    def test_clear_resets_all_state(self):
        self.manager.process_hypothesis("You", hypothesis("hello world"), new_phrase=True)
        self.manager.clear()

        update = self.manager.process_hypothesis("You", hypothesis("fresh"), new_phrase=False)

        self.assertEqual(update.text, "fresh")
        self.assertTrue(update.update_previous)

    def test_longer_reading_of_the_same_audio_replaces_the_text(self):
        for first, second in (("I scream", "Ice cream is good"), ("\u6211\u4eec\u5728", "\u5a01\u5c3c\u65af\u5f88\u6f02\u4eae")):
            self.manager.process_hypothesis("You", hypothesis(first), new_phrase=True)
            update = self.manager.process_hypothesis("You", hypothesis(second, end=13.0), new_phrase=False)
            self.assertEqual(update.text, second)

    def test_rolling_window_keeps_new_text_in_every_script(self):
        texts = {
            "Russian": "\u043e\u0434\u0438\u043d \u0434\u0432\u0430 \u0442\u0440\u0438 \u0447\u0435\u0442\u044b\u0440\u0435 \u043f\u044f\u0442\u044c \u0448\u0435\u0441\u0442\u044c \u0441\u0435\u043c\u044c \u0432\u043e\u0441\u0435\u043c\u044c",
            "Hindi": "\u090f\u0915 \u0926\u094b \u0924\u0940\u0928 \u091a\u093e\u0930 \u092a\u093e\u0901\u091a \u091b\u0939 \u0938\u093e\u0924 \u0906\u0920",
            "Persian": "\u06cc\u06a9 \u062f\u0648 \u0633\u0647 \u0686\u0647\u0627\u0631 \u067e\u0646\u062c \u0634\u0634 \u0647\u0641\u062a \u0647\u0634\u062a",
            "Chinese": "\u6625\u590f\u79cb\u51ac\u4e1c\u5357\u897f\u5317",
        }
        for language, text in texts.items():
            with self.subTest(language=language):
                separator = " " if " " in text else ""
                words = text.split() if separator else list(text)
                self.manager.process_hypothesis("You", hypothesis(separator.join(words[:6])), new_phrase=True)
                update = self.manager.process_hypothesis(
                    "You", hypothesis(separator.join(words[1:]), start=3.0, end=13.0), new_phrase=False)
                self.assertEqual(update.text, text)

    def test_repeated_phrase_does_not_drop_the_text_in_between(self):
        first = "one two three four five six middle one two three four five"
        for segments in ([], [TranscriptSegment(0, 0.0, 4.0, "one two three four five six middle")]):
            with self.subTest(segments=len(segments)):
                self.manager.process_hypothesis("You", hypothesis(first, segments), new_phrase=True)
                update = self.manager.process_hypothesis(
                    "You", hypothesis("one two three four five six seven", start=5.0, end=13.0), new_phrase=False)
                self.assertEqual(update.text, first + " six seven")

    def test_repeated_phrase_without_spaces_does_not_drop_the_text_in_between(self):
        first = "\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e2d\u4e00\u4e8c\u4e09\u56db\u4e94"
        self.manager.process_hypothesis("You", hypothesis(first), new_phrase=True)
        update = self.manager.process_hypothesis("You", hypothesis(
            "\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03", start=5.0, end=13.0), new_phrase=False)
        self.assertEqual(update.text, first + "\u516d\u4e03")

    def test_one_matching_character_at_the_end_is_not_an_overlap(self):
        # The new window starts with the character that the row ends with, by coincidence.
        self.manager.process_hypothesis("You", hypothesis(
            "\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u4e8c"), new_phrase=True)
        update = self.manager.process_hypothesis("You", hypothesis(
            "\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d", start=3.0, end=13.0), new_phrase=False)
        self.assertEqual(update.text, "\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d")

    def test_committed_text_stays_and_open_text_is_replaced(self):
        cases = (
            ("It works. And then", "And then", "Now what?", "It works. Now what?"),
            ('He left. "Really', "Really", '"Really?" she said.', 'He left. "Really?" she said.'),
            ("\u4f60\u597d\u3002\u300c\u5929", "\u5929", "\u300c\u5929\u6c14\u300d", "\u4f60\u597d\u3002\u300c\u5929\u6c14\u300d"),
            ("\u4f60\u597d\u3002\u5929\u6c14", "\u5929\u6c14", "\u5929\u6c14\u5f88\u597d\u3002", "\u4f60\u597d\u3002\u5929\u6c14\u5f88\u597d\u3002"),
            ("\u0920\u0940\u0915 \u0939\u0948\u0964 \u0905\u092c", "\u0905\u092c", "\u0905\u092c \u091a\u0932\u094b\u0964", "\u0920\u0940\u0915 \u0939\u0948\u0964 \u0905\u092c \u091a\u0932\u094b\u0964"),
        )
        for row, open_text, following, expected in cases:
            with self.subTest(row=row):
                self.manager.process_hypothesis("You", hypothesis(row), new_phrase=True)
                self.assertTrue(self.manager.commit("You", open_text, 6.0))
                update = self.manager.process_hypothesis(
                    "You", hypothesis(following, start=6.0, end=13.0), new_phrase=False)
                self.assertEqual(update.text, expected)
                self.assertTrue(update.update_previous)

    def test_commit_needs_the_row_to_end_with_the_open_text(self):
        self.manager.process_hypothesis("You", hypothesis("one two three"), new_phrase=True)
        for open_text in ("four", "", "..."):
            self.assertFalse(self.manager.commit("You", open_text, 6.0))
        self.assertFalse(self.manager.commit("Speaker", "three", 6.0))

    def test_new_phrase_does_not_keep_committed_text(self):
        self.manager.process_hypothesis("You", hypothesis("First one. Second"), new_phrase=True)
        self.manager.commit("You", "Second", 6.0)
        update = self.manager.process_hypothesis("You", hypothesis("Third."), new_phrase=True)
        self.assertEqual(update.text, "Third.")


if __name__ == "__main__":
    unittest.main()
