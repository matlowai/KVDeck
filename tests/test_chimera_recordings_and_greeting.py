"""A spoken turn is written down after the reply, can be examined, and the greeting uses the same voice."""
import asyncio
import base64
import unittest

from kvlink.chimera.chimerad import _going_round_in_circles, build_igor_recording_request
from kvlink.chimera.direct_audio_ws_server import (
    KEPT_RECORDINGS,
    DirectAudioSkydiveSession,
    DualMouthAdapter,
    RecordingShelf,
    describe_recording_slots,
)

PCM = (b"\x00\x20\x00\xe0" * 8000)  # one second of a loud square wave at 16 kHz
DIM = 4


def b64(rows):
    return base64.b64encode(b"".join(bytes([r]) * (DIM * 2) for r in rows)).decode()


class FakeEar:
    """Twelve slots: start, 8 prosody, 2 speech, end. The brain is given them without the prosody."""

    active_version = "test"
    spec = type("Spec", (), {"placeholder_token_id": 1})()

    def __init__(self):
        self.include_xray = False
        self.last_precomputed_payload = None

    def project_pcm16_to_bf16(self, pcm, *, sample_rate=16000, include_xray=False, xray_top_k=2):
        types = ["boundary"] + ["prosody"] * 8 + ["speech"] * 2 + ["boundary"]
        self.last_precomputed_payload = {"precomputed_embeddings_b64": b64(range(12)), "num_tokens": 12, "hidden_size": DIM}
        if include_xray:
            self.last_precomputed_payload["xray_tokens"] = [
                {"idx": i, "slot_type": t, "label": "", "top_neighbors": [{"token": f"w{i}", "cosine": 0.5}] * 7}
                for i, t in enumerate(types)
            ]
        return b"\x00" * (12 * DIM * 2), 12, DIM


HEARD = {"precomputed_embeddings_b64": b64([0, 9, 10, 11]), "num_tokens": 4, "hidden_size": DIM, "hash_feature_digest": "ab" * 32}


class Stream:
    stream_mode = "stateful_stream"

    def __init__(self, log):
        self.log, self.text = log, ""

    async def push_delta(self, piece):
        self.text += piece
        yield b"\x01\x00" * 16, {}

    async def finish(self):
        self.log.append(("finished", self.text))
        yield b"\x01\x00" * 16, {}

    async def abort(self, reason="barge_in"):
        self.log.append(("aborted", reason))
        return {}


class Mouth(DualMouthAdapter):
    """Records how each voice stream was opened."""

    def __init__(self, streaming=True):
        super().__init__(mode="moss_realtime")
        self.streaming, self.log, self.opened, self.whole_lines = streaming, [], [], []

    @property
    def supports_stateful_stream(self):
        return self.streaming

    @property
    def execution_mode(self):
        return "live_neural"

    def open_turn_stream(self, **settings):
        self.opened.append(settings)
        return Stream(self.log)

    async def stream_speech_chunks(self, text, *, chunk_delay_s=0.0):
        self.whole_lines.append(text)
        yield b"\x01\x00" * 16, {}


def make_session(*, mouth=None, recording_fn=None, shelf=None):
    events = []

    async def brain(ctx):
        ctx["heard_payload"] = dict(HEARD)
        await ctx["on_text_delta"]("Sure, happy to. ")
        return {"ok": True, "content": "Sure, happy to.", "token_ids": [1]}

    async def send(event):
        events.append(event)

    session = DirectAudioSkydiveSession(
        ear_bridge=FakeEar(), mouth_adapter=mouth or Mouth(), brain_turn_fn=brain,
        recording_fn=recording_fn, recording_shelf=shelf, send_json_fn=send, chunk_delay_s=0.0,
    )
    return session, events


async def settle(session):
    while session._recording_tasks:
        await asyncio.wait(list(session._recording_tasks))
        await asyncio.sleep(0)  # let the finished ones drop off the list


def only(events, kind):
    return [e for e in events if e["type"] == kind]


class HeardTextTests(unittest.TestCase):
    def test_written_down_after_the_reply_with_the_same_recording(self):
        asked = []

        async def recall(ask):
            asked.append(ask)
            return "open the code editor<|eot|>"

        async def run():
            s, events = make_session(recording_fn=recall)
            await s.commit_utterance(pcm16_override=PCM, wait_for_completion=True)
            await settle(s)
            kinds = [e["type"] for e in events]
            self.assertLess(kinds.index("turn_complete"), kinds.index("heard_text"))
            self.assertEqual(only(events, "heard_text")[0]["text"], "open the code editor")
            self.assertEqual(asked[0]["payload"], HEARD)
            self.assertEqual(asked[0]["instruction"], "Repeat the spoken sentence verbatim.")
            self.assertTrue(asked[0]["greedy"])
            self.assertNotIn("precomputed", str(only(events, "turn_complete")[0]))
            await s.close()

        asyncio.run(run())

    def test_failure_is_reported_and_closing_cancels(self):
        async def broken(ask):
            raise RuntimeError("no brain")

        async def run():
            s, events = make_session(recording_fn=broken)
            await s.commit_utterance(pcm16_override=PCM, wait_for_completion=True)
            await settle(s)
            self.assertFalse(only(events, "heard_text")[0]["ok"])
            started, seen = asyncio.Event(), []

            async def slow(ask):
                seen.append(ask["cancel_event"])
                started.set()
                await asyncio.sleep(30)

            s, events = make_session(recording_fn=slow)
            await s.commit_utterance(pcm16_override=PCM, wait_for_completion=True)
            await started.wait()
            # The next turn does not wait for the words of the last one.
            await asyncio.wait_for(s.commit_utterance(pcm16_override=PCM, wait_for_completion=True), 5)
            await s.close()
            await asyncio.sleep(0)
            self.assertTrue(seen[0].is_set())
            self.assertEqual(only(events, "heard_text"), [])

        asyncio.run(run())


class ExamineTests(unittest.TestCase):
    def test_slots_show_what_he_was_given(self):
        ear = FakeEar()
        ear.project_pcm16_to_bf16(PCM, include_xray=True)
        report = describe_recording_slots({"payload": HEARD, "pcm16": PCM}, ear.last_precomputed_payload)
        self.assertEqual([s["idx"] for s in report["slots"] if s["heard"]], [0, 9, 10, 11])
        speech = [s for s in report["slots"] if s["slot_type"] == "speech"]
        self.assertEqual([s["time_s"] for s in speech], [0.0, 0.5])
        self.assertEqual(speech[0]["loudness_dbfs"], -12.0)
        self.assertEqual(len(speech[0]["neighbors"]), 5)
        self.assertTrue(report["same_as_heard"])
        self.assertEqual(report["facts"]["num_tokens"], 4)

    def test_only_the_owner_reads_and_only_the_last_few_are_kept(self):
        async def recall(ask):
            return "a dog barking" if "Describe" in ask["instruction"] else "hello"

        async def run():
            shelf = RecordingShelf()
            owner, events = make_session(recording_fn=recall, shelf=shelf)
            await owner.commit_utterance(pcm16_override=PCM, wait_for_completion=True)
            await settle(owner)
            key = only(events, "turn_complete")[0]["recording"]["key"]
            sid = owner.session_id
            await owner.close()  # leaving voice mode

            other, replies = make_session(recording_fn=recall, shelf=shelf)
            ask = {"session_id": sid, "turn_id": 1, "request_id": "r"}
            for bad in ({**ask, "key": "guess"}, {**ask, "key": "é"}, ask):
                await other.handle_control_message({**bad, "type": "examine_raw"})
                await other.handle_control_message({**bad, "type": "examine"})
            await settle(other)
            self.assertTrue(replies and not any(r["ok"] for r in replies))
            self.assertNotIn(HEARD["precomputed_embeddings_b64"], str(replies))
            replies.clear()
            await other.handle_control_message({**ask, "key": key, "type": "examine"})
            await other.handle_control_message({**ask, "key": key, "type": "decode", "mode": "describe"})
            await other.handle_control_message({**ask, "key": key, "type": "decode", "mode": "ask", "question": " "})
            await settle(other)
            self.assertEqual(only(replies, "examine_report")[0]["heard"], "hello")
            self.assertNotIn(HEARD["precomputed_embeddings_b64"], str(replies))
            texts = sorted(r.get("text", r.get("error")) for r in only(replies, "decode_result"))
            self.assertEqual(texts, ["Ask a question, or pick a known way to decode.", "a dog barking"])
            replies.clear()
            await other.handle_control_message({**ask, "key": key, "type": "examine_raw"})
            await settle(other)
            self.assertEqual(replies[0]["data_b64"], HEARD["precomputed_embeddings_b64"])

            for turn in range(2, KEPT_RECORDINGS + 2):
                shelf.add(sid, key, turn, {})
            self.assertIsNone(shelf.get(sid, key, 1))
            self.assertIsNotNone(shelf.get(sid, key, KEPT_RECORDINGS + 1))

        asyncio.run(run())

    def test_the_question_is_asked_the_way_the_ear_was_trained(self):
        _, body = build_igor_recording_request(
            HEARD, "Repeat the spoken sentence verbatim.<|eot|>", igor_audio_url="http://127.0.0.1:18820", greedy=True
        )
        self.assertEqual(
            body["text"],
            "<|begin_of_text|><|start|>user<|message|><|patch|>\nRepeat the spoken sentence verbatim.<|eot|>"
            "<|start|>assistant to=user<|message|>",
        )
        self.assertEqual(body["sampling_params"]["temperature"], 0.0)
        self.assertGreaterEqual(body["sampling_params"]["max_new_tokens"], 65_536)


class RunawayTests(unittest.TestCase):
    def test_endless_repetition_is_recognised_and_ordinary_text_is_not(self):
        self.assertTrue(_going_round_in_circles("A man, " * 1000))
        ordinary = " ".join(f"{i * 7919 % 100003} {i}" for i in range(600))
        self.assertFalse(_going_round_in_circles(ordinary))
        self.assertFalse(_going_round_in_circles("no no no"))


class GreetingVoiceTests(unittest.TestCase):
    GREETING = {"type": "voice_greeting", "mode": "static", "text": "Yo! Ready when you are."}

    def test_greeting_and_speaker_test_open_the_voice_exactly_as_a_reply_does(self):
        async def run():
            mouth = Mouth()
            s, events = make_session(mouth=mouth)
            await s.commit_utterance(pcm16_override=PCM, wait_for_completion=True)
            await s.handle_control_message(self.GREETING)
            await s.handle_control_message({"type": "test_mouth", "text": "Speaker check"})
            self.assertEqual(len(mouth.opened), 3)
            self.assertEqual(mouth.opened[1:], [mouth.opened[0]] * 2)
            self.assertEqual(mouth.whole_lines, [])
            self.assertIn(("finished", "Yo! Ready when you are."), mouth.log)
            chunks = [e for e in only(events, "speak_chunk") if e["turn_id"] == 0]
            self.assertTrue(chunks[0]["is_calibration_greeting"])
            kinds = [e["type"] for e in events]
            last_greeting_sound = max(i for i, e in enumerate(events) if e.get("is_calibration_greeting") and e["type"] == "speak_chunk")
            self.assertGreater(kinds.index("voice_greeting_ack"), last_greeting_sound)
            await s.close()

        asyncio.run(run())

    def test_interrupting_the_greeting_stops_the_voice(self):
        async def run():
            mouth = Mouth()
            s, events = make_session(mouth=mouth)

            async def on_audio(chunk):
                await s.handle_barge_in(reason="user")

            s._send_bytes_fn = on_audio
            await s.handle_control_message(self.GREETING)
            self.assertEqual(mouth.log, [("aborted", "barge_in")])
            self.assertEqual(len(only(events, "speak_chunk")), 1)
            self.assertFalse(s._is_speaking)
            self.assertEqual(events[-1]["type"], "voice_greeting_ack")
            await s.close()

        asyncio.run(run())

    def test_a_voice_service_without_streaming_speaks_the_whole_line(self):
        async def run():
            mouth = Mouth(streaming=False)
            s, _ = make_session(mouth=mouth)
            await s.handle_control_message(self.GREETING)
            self.assertEqual(mouth.opened, [])
            self.assertEqual(mouth.whole_lines, ["Yo! Ready when you are."])
            await s.close()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
