"""Live conversation: interruptions, turn-taking and hanging up."""
import asyncio
import json

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from test_sales_ai import PHONE, H, add, make, signed

from sales_ai import agent as agent_module
from sales_ai.agent import Decision
from sales_ai.live import LiveCall
from sales_ai.main import create_app


class ScriptedAgent:
    """Replaces Claude's stream with fixed replies, sent one word at a time."""
    def __init__(self, ai, *replies, word_delay=0.0, think=0.0):
        self.replies, self.word_delay, self.think, self.seen = list(replies), word_delay, think, []
        ai.agent.stream = self.stream

    async def stream(self, lead, turns):
        self.seen.append(turns)
        await asyncio.sleep(self.think)
        d = self.replies.pop(0)
        d = d if isinstance(d, Decision) else Decision(d, source="claude")
        yield d
        for word in d.reply.split():
            yield word + " "
            await asyncio.sleep(self.word_delay)


class Line:
    """One phone line: collects what is said and lets the test talk back."""
    def __init__(self, ai, channel="phone", **timing):
        self.ai, self.out, self.queue = ai, [], asyncio.Queue()
        self.id = ai.start_call(add(ai), channel)
        self.call = LiveCall(ai, ai.call(self.id), self._send)
        self.call.WORDS_PER_SECOND, self.call.SILENCE_SECONDS, self.call.GOODBYE_SECONDS = 1e6, 60, 0.05
        for k, v in timing.items():
            setattr(self.call, k, v)

    async def _send(self, message):
        self.out.append(message)

    async def _messages(self):
        while (m := await self.queue.get()) is not None:
            yield json.dumps(m)

    async def __aenter__(self):
        self.task = asyncio.create_task(self.call.run(self._messages()))
        await asyncio.sleep(0.01)
        self.out.clear()
        return self

    async def __aexit__(self, *_):
        self.queue.put_nowait(None)
        await self.task

    async def says(self, text, wait=0.03):
        self.queue.put_nowait({"type": "prompt", "voicePrompt": text, "last": True})
        await asyncio.sleep(wait)

    async def cuts_in(self, heard, wait=0.02):
        self.queue.put_nowait({"type": "interrupt", "utteranceUntilInterrupt": heard, "durationUntilInterruptMs": 1})
        await asyncio.sleep(wait)

    @property
    def spoken(self):
        return "".join(m.get("token", "") for m in self.out).strip()

    def turn(self, n, role="agent"):
        return next(t for t in self.ai.turns(self.id) if t["n"] == n and t["role"] == role)


def live_test(fn):
    def run(tmp_path):
        asyncio.run(fn(make(tmp_path, live=True, live_conversation=True)))
    run.__name__ = fn.__name__
    return run


# ---- interruptions -------------------------------------------------------
@live_test
async def test_agent_stops_when_interrupted_and_remembers_what_was_heard(ai):
    claude = ScriptedAgent(ai, "one two three four five six seven eight", "It is 49 dollars.", word_delay=0.02)
    async with Line(ai) as line:
        await line.says("Tell me more", wait=0.05)
        await line.cuts_in("one two")
        said = line.spoken
        await asyncio.sleep(0.1)
        assert line.spoken == said and "eight" not in said  # it really stopped
        assert (line.turn(1)["text"], line.turn(1)["interrupted"]) == ("one two", 1)
        await line.says("How much is it?", wait=0.15)
        assert line.turn(2)["text"] == "It is 49 dollars."
    messages = ai.agent._messages(claude.seen[1])
    assert messages[-2:] == [{"role": "assistant", "content": "one two—"},
                             {"role": "user", "content": "[They interrupted here] How much is it?"}]


@live_test
async def test_interrupting_after_the_text_was_sent_still_counts(ai):
    ScriptedAgent(ai, "This is a long explanation of everything.")
    async with Line(ai) as line:
        await line.says("Go on")
        await line.cuts_in("[warmly] This is a long")
        assert line.turn(1)["text"] == "This is a long"


@live_test
async def test_pausing_mid_thought_is_one_turn(ai):
    claude = ScriptedAgent(ai, "Understood.", think=0.05)
    async with Line(ai) as line:
        await line.says("We use Outlook", wait=0.01)
        await line.says("but only for support", wait=0.1)
        assert line.spoken == "Understood."
        assert claude.seen[-1][-1]["text"] == "We use Outlook but only for support"
        assert line.call.n == 1


@live_test
async def test_ai_disclosure_cannot_be_interrupted(ai):
    line = Line(ai)
    task = asyncio.create_task(line.call.run(line._messages()))
    await asyncio.sleep(0.01)
    assert "AI assistant" in line.out[0]["token"] and line.out[0]["interruptible"] is False
    assert "interruptible" not in line.out[1]
    await line.cuts_in("We help")
    assert "AI assistant" in line.turn(0)["text"] and line.turn(0)["text"].endswith("We help")
    await line.cuts_in("Hi Asha, this is")
    assert line.turn(0)["text"] == line.out[0]["token"].strip()
    line.queue.put_nowait(None)
    await task


# ---- ending the call -----------------------------------------------------
BOOKED = Decision("Great, see you then. Goodbye.", "book_meeting", "Tuesday 3 PM", source="claude")


@live_test
async def test_goodbye_finishes_before_hanging_up(ai):
    ScriptedAgent(ai, BOOKED)
    async with Line(ai) as line:
        await line.says("Tuesday 3 PM")
        assert ai.call(line.id)["status"] == "active"  # still saying goodbye
        await line.says("Great, thanks, bye!", wait=0.08)
        assert line.out[-1] == {"type": "end"}
    call = ai.call(line.id)
    assert (call["outcome"], call["meeting_time"], line.call.n) == ("meeting", "Tuesday 3 PM", 1)


@live_test
async def test_meeting_survives_hanging_up_during_the_goodbye(ai):
    ScriptedAgent(ai, BOOKED)
    async with Line(ai, GOODBYE_SECONDS=30) as line:
        await line.says("Tuesday 3 PM")
        ai.finish(line.id, "no_outcome")  # Twilio reports the hang-up first
    call = ai.call(line.id)
    assert (call["outcome"], call["meeting_time"]) == ("meeting", "Tuesday 3 PM")


@live_test
async def test_prospect_can_reopen_the_conversation(ai):
    ScriptedAgent(ai, Decision("No problem, bye.", "close", source="claude"), "It is 49 dollars.")
    async with Line(ai, GOODBYE_SECONDS=0.1) as line:
        await line.says("Not for us")
        await line.says("Wait, what does it cost?", wait=0.2)
        call = ai.call(line.id)
        assert (call["status"], call["pending_outcome"]) == ("active", "")
        assert line.turn(2)["text"] == "It is 49 dollars."


@live_test
async def test_opt_out_is_saved_at_once_and_is_final(ai):
    async with Line(ai, GOODBYE_SECONDS=30) as line:
        await line.says("Stop calling me")
        assert ai.lead(1)["status"] == "do_not_call"
        assert line.out[0]["interruptible"] is False
        await line.says("Actually, what does it cost?")
        assert line.call.n == 1


@live_test
async def test_silence_is_checked_once_then_ends(ai):
    async with Line(ai, SILENCE_SECONDS=0.03) as line:
        await asyncio.sleep(0.4)
        assert "didn't catch that" in line.spoken and "Goodbye" in line.spoken
        assert line.out[-1] == {"type": "end"}
    assert ai.call(line.id)["outcome"] == "no_outcome"


# ---- emotion -------------------------------------------------------------
@live_test
async def test_tone_directs_the_voice_but_stays_out_of_the_transcript(ai):
    ScriptedAgent(ai, Decision("Sorry about that.", mood="annoyed", tone="sympathetic", source="claude"))
    async with Line(ai) as line:
        await line.says("You people never listen")
        assert line.spoken == "[sympathetically] Sorry about that."
        assert line.turn(1)["text"] == "Sorry about that."
        assert line.turn(1, "prospect")["mood"] == "annoyed"


# ---- Claude streaming ----------------------------------------------------
def stream_of(*chunks):
    """A fake Claude server that streams the given pieces of text."""
    events = [("message_start", {"message": {"id": "m", "type": "message", "role": "assistant", "model": "x", "content": [],
                                             "stop_reason": None, "stop_sequence": None,
                                             "usage": {"input_tokens": 1, "output_tokens": 1}}}),
              ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}})]
    events += [("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": c}}) for c in chunks]
    events += [("content_block_stop", {"index": 0}),
               ("message_delta", {"delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 9}}),
               ("message_stop", {})]
    body = "".join(f"event: {k}\ndata: {json.dumps({'type': k} | v)}\n\n" for k, v in events)
    return lambda request: httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=body)


def collect(ai, handler, said="hello"):
    ai.agent.live_client = anthropic.AsyncAnthropic(
        api_key="test", http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))

    async def run():
        turns = [{"n": 0, "role": "agent", "text": "Hi"}, {"n": 1, "role": "prospect", "text": said}]
        return [x async for x in ai.agent.stream(ai.lead(add(ai)), turns)]
    return asyncio.run(run())


def test_reply_is_streamed_after_the_decision(tmp_path):
    out = collect(make(tmp_path), stream_of(
        '{"mood":"curious","action":"cont', 'inue","meeting_time":"","email":"","tone":"warm",', '"reply":"Good ',
        'question. [laughs] It\'s \\"easy', '\\"."}'))
    assert (out[0].action, out[0].mood, out[0].tone) == ("continue", "curious", "warm")
    assert len(out) >= 3 and "".join(out[1:]) == 'Good question. laughs It\'s "easy".'


def test_meeting_without_a_time_is_caught_before_speaking(tmp_path):
    out = collect(make(tmp_path), stream_of(
        '{"mood":"neutral","action":"send_info","meeting_time":"","email":"","tone":"warm","reply":"Sent! Bye."}'))
    assert out[0].action == "continue" and "email address" in out[1] and "Bye" not in out[1]


@pytest.mark.parametrize("handler", [
    lambda r: httpx2.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "x"}}),
    stream_of("not json"),
    stream_of(""),
])
def test_rules_answer_when_the_stream_fails(tmp_path, handler):
    out = collect(make(tmp_path), handler)
    assert out[0].source == "rules" and out[1]


def test_slow_claude_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_module, "FIRST_WORD_SECONDS", 0.05)

    class Slow(httpx2.AsyncByteStream):
        async def __aiter__(self):
            yield b"event: ping\ndata: {\"type\": \"ping\"}\n\n"
            await asyncio.sleep(5)
    out = collect(make(tmp_path), lambda r: httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=Slow()))
    assert out[0].source == "rules"


# ---- through the real web app --------------------------------------------
def test_phone_call_is_handed_to_conversation_relay(tmp_path):
    ai = make(tmp_path, live=True, live_conversation=True)
    web = TestClient(create_app(ai))
    call = ai.start_call(add(ai), "phone")
    xml = signed(web, f"/twilio/answer?call_id={call}", {}).text
    assert f'url="wss://demo.example/live/{call}/{ai.live_token(call)}"' in xml
    assert 'interruptible="speech"' in xml and 'voice="UgBBYS2sOqTuMpoF3BR0-v4"' in xml
    with web.websocket_connect(f"/live/{call}/{ai.live_token(call)}") as ws:
        ws.send_json({"type": "setup", "callSid": "CA1"})
        assert "AI assistant" in ws.receive_json()["token"]
        ws.receive_json()
        ws.send_text("not json")
        ws.send_json({"type": "prompt", "voicePrompt": "Yes, Tuesday at 3 pm", "last": True})
        assert "noted that time" in ws.receive_json()["token"]
        assert ws.receive_json()["last"]
    signed(web, f"/twilio/live-ended?call_id={call}", {"SessionStatus": "completed"})
    assert ai.call(call)["outcome"] == "meeting"


def test_wrong_token_or_second_connection_is_refused(tmp_path):
    ai = make(tmp_path)
    web = TestClient(create_app(ai))
    call = ai.start_call(add(ai), "demo")
    with pytest.raises(WebSocketDisconnect), web.websocket_connect(f"/live/{call}/wrong"):
        pass
    good = f"/live/{call}/{ai.live_token(call)}"
    with web.websocket_connect(good):
        with pytest.raises(WebSocketDisconnect), web.websocket_connect(good):
            pass


def test_call_continues_the_simple_way_if_live_mode_breaks(tmp_path):
    ai = make(tmp_path, live=True, live_conversation=True)
    web = TestClient(create_app(ai))
    call = ai.start_call(add(ai), "phone")
    xml = signed(web, f"/twilio/live-ended?call_id={call}", {"SessionStatus": "failed", "ErrorCode": "64102"}).text
    assert "<Gather" in xml and "AI assistant" in xml and ai.call(call)["status"] == "active"


def test_demo_call_through_the_web_app(tmp_path):
    web = TestClient(create_app(make(tmp_path)))
    lead = web.post("/api/leads", json={"name": "A B", "phone": PHONE}, headers=H).json()["id"]
    call = web.post(f"/api/leads/{lead}/demo", headers=H).json()["call_id"]
    token = web.get(f"/api/leads/{lead}").json()["calls"][0]["live_token"]
    with web.websocket_connect(f"/live/{call}/{token}") as ws:
        ws.receive_json(), ws.receive_json()
        ws.send_json({"type": "prompt", "voicePrompt": "not interested"})
        assert ws.receive_json()["n"] == 1
        ws.receive_json()
    assert web.get(f"/api/leads/{lead}").json()["calls"][0]["outcome"] == "not_interested"
    assert web.post(f"/api/leads/{lead}/call", headers=H).status_code == 409
