"""A live, interruptible conversation over a WebSocket.

Twilio Conversation Relay turns the caller's speech into text and our text into
speech. This file decides when to talk, when to stop and when to hang up. The
browser demo speaks the same messages, so both run through exactly this code.

In:   prompt     the prospect finished a sentence
      interrupt  the prospect spoke over the agent, with the words they heard
Out:  text       a piece of the reply, spoken as soon as it arrives
      end        hang up
"""
import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable

from .agent import Decision
from .service import SalesAI

log = logging.getLogger(__name__)

# ElevenLabs v3 and v4 act out short directions in square brackets.
VOICE_TAGS = {"warm": "[warmly]", "cheerful": "[cheerfully]", "curious": "[curious]", "calm": "[calmly]",
              "sympathetic": "[sympathetically]", "amused": "[chuckles]"}
FAREWELL = re.compile(r"\W*((ok(ay)?|alright|great|thanks?|thank you|cheers|perfect|you too|bye|bye bye|goodbye|"
                      r"see you|take care|have a (good|nice|great) (day|one))\W*)+", re.I)


class LiveCall:
    WORDS_PER_SECOND = 2.6   # how fast the voice speaks, to estimate when it will finish
    SILENCE_SECONDS = 8.0    # after the agent stops talking
    GOODBYE_SECONDS = 1.5    # leave room for "bye" before hanging up

    def __init__(self, ai: SalesAI, call: dict, send: Callable[[dict], Awaitable[None]]):
        self.ai, self.id, self.lead_id, self._send = ai, call["id"], call["lead_id"], send
        self.demo = call["channel"] == "demo"
        self.expressive = not self.demo and bool(re.search(r"-v[34]\b", ai.s.live_voice))
        self.n = 0                  # current turn
        self.sent = ""              # the part of the current reply already sent to the voice
        self.source = "script"
        self.agreed = ("", "")      # outcome and meeting time before the current turn
        self.reply: asyncio.Task | None = None
        self.timer: asyncio.Task | None = None  # waits for silence, or for the goodbye to finish
        self.ending = ""            # the outcome, while the goodbye is being spoken
        self.over = False

    # ---- messages in -----------------------------------------------------
    async def run(self, messages: AsyncIterator[str]) -> None:
        try:
            await self._open()
            async for raw in messages:
                try:
                    message = json.loads(raw)
                    kind = message.get("type")
                except (ValueError, AttributeError):
                    continue
                if kind == "prompt" and message.get("last", True):
                    await self.heard(str(message.get("voicePrompt") or "").strip()[:1000])
                elif kind == "interrupt":
                    await self.interrupted(str(message.get("utteranceUntilInterrupt") or ""))
                elif kind == "error":
                    log.warning("Conversation Relay, call %s: %s", self.id, message.get("description"))
        finally:
            await self._stop(self.reply)
            await self._stop(self.timer)
            # On the phone, Twilio's webhooks close the call, because it may carry on without live mode.
            if self.ending and not self.over:
                self.ai.finish(self.id, self.ending)

    async def _open(self) -> None:
        turns = self.ai.turns(self.id)
        self.n = max(t["n"] for t in turns)
        if self.n:
            return  # the browser page was reloaded in the middle of a demo call
        disclosure, pitch = self.ai.agent.opening(self.ai.lead(self.lead_id))
        await self._speak(f"{disclosure} ", last=True, interruptible=False)
        await self._speak(pitch, last=True)
        self._wait_for_answer(f"{disclosure} {pitch}")

    async def heard(self, text: str) -> None:
        if self.over or not text:
            return
        if self.ending and FAREWELL.fullmatch(text):
            return  # they are just saying bye back
        if self._replying():
            await self._stop(self.reply)
            if not self.sent:
                # They paused, then carried on before we spoke. Treat it as one thought.
                before = next(t["text"] for t in self.ai.turns(self.id) if t["n"] == self.n and t["role"] == "prospect")
                self.ai.set_pending(self.id, *self.agreed)
                await self._answer(f"{before} {text}".strip(), same_turn=True)
                return
            self._save(self.sent, interrupted=True)
        if self.ending:  # the goodbye wasn't the end after all
            self._forget_refusal()
            self.ending = ""
        await self._answer(text)

    async def interrupted(self, heard: str) -> None:
        if self.over:
            return
        heard = " ".join(re.sub(r"\[[^\]]*\]", "", heard).split())
        if self._replying():
            if not self.sent:
                return  # nothing of this reply has been spoken yet
            await self._stop(self.reply)
            self._forget_refusal()
        elif self.ending:
            self._start_timer(self._hang_up(6))  # give them time to finish what they are saying
        if self.n == 0:
            disclosure = self.ai.agent.opening(self.ai.lead(self.lead_id))[0]
            if disclosure.startswith(heard):
                heard = disclosure
            elif not heard.startswith(disclosure):
                heard = f"{disclosure} {heard}"
        self._save(heard, interrupted=True)
        if not self.ending:
            self._wait_for_answer("")

    # ---- answering -------------------------------------------------------
    async def _answer(self, text: str, same_turn: bool = False) -> None:
        await self._stop(self.timer)
        if not same_turn:
            self.n += 1
            call = self.ai.call(self.id)
            self.agreed = (call["pending_outcome"], call["meeting_time"])
        self.sent = ""
        self.ai.save_prospect(self.id, self.n, text)
        self.reply = asyncio.create_task(self._write_reply())

    async def _write_reply(self) -> None:
        started, outcome = 0.0, ""
        try:
            async for item in self._decide():
                if isinstance(item, Decision):
                    self.source = item.source
                    outcome = self.ai.apply_decision(self.id, self.lead_id, self.n, item)
                    outcome = outcome or item.outcome
                    if outcome == "do_not_call":  # final, whatever happens next
                        self.ai.finish(self.id, outcome)
                        self.over = True
                    tag, tone = VOICE_TAGS.get(item.tone, ""), item.tone
                    continue
                if not started:
                    started = time.monotonic()
                    if tag and self.expressive:
                        item = f"{tag} {item}"
                self.sent += re.sub(r"^\[[^\]]*\] ", "", item)
                await self._speak(item, interruptible=not self.over, tone=tone)
            await self._speak("", last=True)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Call %s: reply failed", self.id)
            self._wait_for_answer("")
            return
        self.sent = self.sent.strip()
        self._save(self.sent, interrupted=False, ends=bool(outcome))
        remaining = len(self.sent.split()) / self.WORDS_PER_SECOND - (time.monotonic() - started)
        if outcome:
            self.ending = outcome
            self._start_timer(self._hang_up(max(0, remaining) + self.GOODBYE_SECONDS))
        else:
            self._wait_for_answer(self.sent)

    async def _decide(self) -> AsyncIterator[Decision | str]:
        lead, turns = self.ai.lead(self.lead_id), self.ai.turns(self.id)
        if not turns[-1]["text"]:
            reply, outcome = self.ai.after_silence(self.n, turns)
        elif self.n >= self.ai.s.max_live_turns:
            reply, outcome = ("I don't want to take up more of your time. A colleague will follow up. Goodbye.",
                              "no_outcome")
        else:
            async for item in self.ai.agent.stream(lead, turns):
                yield item
            return
        yield Decision(reply, source="script", outcome=outcome)
        yield reply

    # ---- timing ----------------------------------------------------------
    def _wait_for_answer(self, speaking: str) -> None:
        """If nobody says anything, ask once more, then say goodbye."""
        if self.demo:
            return  # someone typing needs time to think
        async def silence():
            await asyncio.sleep(len(speaking.split()) / self.WORDS_PER_SECOND + self.SILENCE_SECONDS)
            self.timer = None  # so answering doesn't cancel this very task
            await self._answer("")
        self._start_timer(silence())

    async def _hang_up(self, seconds: float) -> None:
        await asyncio.sleep(seconds)
        self.over = True
        self.ai.finish(self.id, self.ending)
        await self._send({"type": "end"})

    def _start_timer(self, job) -> None:
        if self.timer:
            self.timer.cancel()
        self.timer = asyncio.create_task(job)

    # ---- helpers ---------------------------------------------------------
    def _replying(self) -> bool:
        return bool(self.reply and not self.reply.done())

    def _forget_refusal(self) -> None:
        """They are talking again, so a "no" may not stand. An agreed meeting or email still does."""
        call = self.ai.call(self.id)
        if call["pending_outcome"] not in ("meeting", "send_info"):
            self.ai.set_pending(self.id, *self.agreed)

    def _save(self, text: str, interrupted: bool, ends: bool = False) -> None:
        self.ai.save_reply(self.id, self.n, text.strip(), self.source if self.n else "script", ends, interrupted)

    async def _speak(self, text: str, last: bool = False, interruptible: bool = True, tone: str = "") -> None:
        message = {"type": "text", "token": text, "last": last}
        if not interruptible:
            message["interruptible"] = False
        if self.demo:  # extra details for our own page; Twilio doesn't know these fields
            message |= {"n": self.n, "tone": tone}
        await self._send(message)

    @staticmethod
    async def _stop(task: asyncio.Task | None) -> None:
        if task and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
