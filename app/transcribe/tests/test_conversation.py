"""Tests for keeping the conversation in memory and in the database."""

import threading
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

from sqlalchemy import create_engine, event, text
from sqlalchemy.pool import StaticPool

from app.transcribe import constants
from app.transcribe.core import conversation
from app.transcribe.db.conversation import Conversations

CONFIG = {
    "General": {
        "system_prompt": "Be helpful",
        "initial_convo": {
            "first": {"role": "You", "content": "Hello"},
            "second": {"role": "assistant", "content": "Hi"},
        },
    },
    "OpenAI": {"response_lang": None},
}


class TestConversation(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
        self.addCleanup(self.engine.dispose)
        table = Conversations(self.engine)
        database = SimpleNamespace(get_invocation_id=lambda: 1, get_object=lambda name: table)
        for name, value in (("appdb", lambda: database),
                            ("configuration", SimpleNamespace(Config=lambda **_: SimpleNamespace(data=CONFIG)))):
            patcher = patch.object(conversation, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        self.shown = []
        self.convo = conversation.Conversation(context=SimpleNamespace(previous_response=None))
        self.convo.set_handlers(lambda *args: self.shown.append(("update", *args)),
                                lambda *args: self.shown.append(("insert", *args)))
        self.statements = []
        event.listen(self.engine, "before_cursor_execute",
                     lambda _conn, _cursor, statement, *_: self.statements.append(statement.split()[0]))

    def say(self, persona, words, update_previous=False):
        self.convo.update_conversation(persona=persona, text=words, time_spoken=datetime.utcnow(),
                                       update_previous=update_previous)

    def stored(self):
        with self.engine.connect() as connection:
            return [tuple(row) for row in connection.execute(text("SELECT Speaker, Text FROM Conversations ORDER BY Id"))]

    def test_streamed_response_does_not_use_the_database(self):
        for words in ("One", "One two", "One two three"):
            self.say(constants.PERSONA_ASSISTANT, words, update_previous=True)

        self.assertEqual(self.statements, [])
        self.assertEqual(self.convo.get_conversation([constants.PERSONA_ASSISTANT]), "assistant: [One two three]\n\n")
        self.assertEqual(self.shown, [])

    def test_rows_are_either_returned_or_sent_to_the_handlers(self):
        self.say("Speaker", "one\ntwo")
        self.say("You", "yes")
        shown = []
        rows = self.convo.set_handlers(lambda *args: shown.append(args), lambda *args: shown.append(args))
        self.say("Speaker", "one two", update_previous=True)
        self.say("Speaker", "three")

        self.assertEqual(rows, [("You", "You: [Hello]\n"), ("Speaker", "Speaker: [one\ntwo]\n"),
                                ("You", "You: [yes]\n")])
        self.assertEqual(shown, [("Speaker", "Speaker: [one two]\n"), ("Speaker", "Speaker: [three]\n")])

    def test_handlers_can_tell_which_rows_are_from_before_a_clear(self):
        shown = []
        self.convo.set_handlers(None, lambda persona, row: shown.append((self.convo.clear_count, row)))
        is_done = threading.Event()

        def speak():
            number = 0
            while not is_done.is_set():
                number += 1
                self.say("Speaker", str(number))

        thread = threading.Thread(target=speak)
        thread.start()
        for _ in range(20):
            self.convo.clear_conversation_data()
        is_done.set()
        thread.join()

        rows = "".join(row + "\n" for count, row in shown if count == self.convo.clear_count)
        self.assertEqual(rows, self.convo.get_conversation(["Speaker"]))

    def test_clear_waits_until_a_partial_row_is_queued(self):
        """Otherwise the window takes an old partial row for one from after the clear."""
        counts = []
        clear = threading.Thread(target=self.convo.clear_conversation_data)

        def partial(*_):
            clear.start()       # at the worst moment: the handler is chosen, but the row is not queued yet
            clear.join(0.2)
            counts.append(self.convo.clear_count)

        self.convo.set_handlers(None, None, partial=partial)
        self.assertTrue(self.convo.publish_partial("Speaker", "old", partial_id="1"))
        clear.join(5)
        self.assertEqual((counts, self.convo.clear_count), ([0], 1))

    def test_transcript_update_is_one_statement(self):
        self.say("Speaker", "one")
        self.say("Speaker", "one two", update_previous=True)
        self.say("Speaker", "one two three", update_previous=True)

        self.assertEqual(self.statements, ["INSERT", "UPDATE", "UPDATE"])
        self.assertEqual(self.stored(), [("Speaker", "one two three")])
        self.assertEqual(self.shown, [(kind, "Speaker", f"Speaker: [{words}]\n") for kind, words in (
            ("insert", "one"), ("update", "one two"), ("update", "one two three"))])

    def test_update_changes_the_latest_row_of_the_same_person(self):
        self.say("Speaker", "first")
        self.say("Speaker", "second")
        self.say("You", "mine")
        self.say("Speaker", "second changed", update_previous=True)
        self.say("You", "mine changed", update_previous=True)

        self.assertEqual(self.stored(), [("Speaker", "first"), ("Speaker", "second changed"), ("You", "mine changed")])

    def test_row_keeps_its_id_after_updates(self):
        self.say("Speaker", "first")
        self.say("Speaker", "second", update_previous=True)
        convo_id = self.convo.get_convo_id("Speaker", "[second]")

        self.convo.update_conversation_by_id("Speaker", convo_id, "edited")

        self.assertEqual(self.stored(), [("Speaker", "edited")])
        self.assertEqual(self.convo.get_conversation(["Speaker"]), "Speaker: [edited]\n\n")

    def test_rows_from_before_a_clear_do_not_change(self):
        self.say("Speaker", "before")
        self.convo.clear_conversation_data()
        self.say("Speaker", "after")
        self.say("Speaker", "after more", update_previous=True)

        self.assertEqual(self.stored(), [("Speaker", "before"), ("Speaker", "after more")])

    def test_new_system_prompt_is_not_stored(self):
        self.say(constants.PERSONA_SYSTEM, "Be brief", update_previous=True)

        self.assertEqual(self.statements, [])
        self.assertIn("Be brief", self.convo.get_conversation([constants.PERSONA_SYSTEM]))


if __name__ == "__main__":
    unittest.main()
