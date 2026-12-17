"""Simulate a busy campaign of live, interruptible calls: python simulate.py 100

Runs the real app, database and webhooks, but Twilio, Claude and the people
answering are all simulated. It calls nobody and costs nothing.
"""
import asyncio
import json
import logging
import random
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import httpx
import uvicorn
from twilio.request_validator import RequestValidator
from websockets.asyncio.client import connect

from sales_ai.agent import Agent
from sales_ai.config import Settings, load_settings
from sales_ai.integrations import Phone
from sales_ai.main import create_app
from sales_ai.service import SalesAI

PORT, PUBLIC = 8765, "https://simulation.example"
CLAUDE_SECONDS, TALK_SECONDS = 1.0, (2, 5)
PEOPLE = [["Yes, go ahead", "Tuesday at 3 pm works"], ["Can you email me something?", "Sure, it's me@shop.example"],
          ["Not interested, thanks"], ["Who is this?", "No thanks"], ["Please stop calling me"], None]  # None = no answer


class SlowAgent(Agent):
    """The backup rules, with a delay standing in for Claude's thinking time."""
    async def stream(self, lead, turns):
        await asyncio.sleep(CLAUDE_SECONDS)
        async for item in super().stream(lead, turns):
            yield item


async def person(web: httpx.AsyncClient, ai: SalesAI, call_id: int, waits: list, errors: list) -> None:
    """Plays Twilio plus one person who picks up the phone."""
    async def webhook(path: str, form: dict) -> None:
        signature = RequestValidator("simulated").compute_signature(PUBLIC + path, form)
        (await web.post(path, data=form, headers={"X-Twilio-Signature": signature})).raise_for_status()

    async def talk(lines: list[str]) -> None:
        async with connect(f"ws://127.0.0.1:{PORT}/live/{call_id}/{ai.live_token(call_id)}") as ws:
            for line in lines:
                await asyncio.sleep(random.uniform(*TALK_SECONDS))
                if random.random() < 0.3:  # some people talk over the agent
                    await ws.send(json.dumps({"type": "interrupt", "utteranceUntilInterrupt": "Hi"}))
                await ws.send(json.dumps({"type": "prompt", "voicePrompt": line, "last": True}))
                start = time.perf_counter()
                while True:
                    reply = json.loads(await asyncio.wait_for(ws.recv(), 30))
                    if reply["type"] == "end":
                        return
                    if reply["token"] and "AI assistant" not in reply["token"] and "stop calling" not in reply["token"]:
                        waits.append(time.perf_counter() - start)
                        break
            async for _ in ws:  # listen to the goodbye until the agent hangs up
                pass
    try:
        await asyncio.sleep(random.uniform(1, 3))
        lines = random.choice(PEOPLE)
        if lines:
            await webhook(f"/twilio/answer?call_id={call_id}", {"CallSid": "x"})
            hangs_up = asyncio.create_task(asyncio.wait_for(talk(lines), 60))
            while not hangs_up.done() and ai.call(call_id)["status"] == "active":
                await asyncio.sleep(0.3)
            hangs_up.cancel()
            await asyncio.gather(hangs_up, return_exceptions=True)
            if not hangs_up.cancelled() and hangs_up.exception():
                errors.append(repr(hangs_up.exception()))
    except Exception as e:
        errors.append(repr(e))
    await webhook(f"/twilio/status?call_id={call_id}",
                  {"CallStatus": "completed" if lines else "no-answer", "CallDuration": "20"})


async def main(lines: int) -> None:
    leads = lines * 3
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        s = Settings(twilio_sid="AC", twilio_token="simulated", twilio_number="+15550000000", public_base_url=PUBLIC,
                     admin_password="x", allowed_numbers=["*"], call_start_hour=0, call_end_hour=24,
                     live_conversation=True,
                     max_concurrent_calls=lines, calls_per_second=80, db_path=str(Path(folder) / "sim.db"),
                     campaign=load_settings().campaign)
        phone, placed = Phone(s), []
        phone.client = SimpleNamespace(
            calls=SimpleNamespace(create=lambda **kw: placed.append(int(kw["url"].split("=")[1])) or SimpleNamespace(sid="CA")),
            messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(sid="SM")))
        ai = SalesAI(s, agent=SlowAgent(s), phone=phone)
        for i in range(leads):
            ai.save_lead({"name": f"Person {i}", "phone": f"+1555{i:07d}", "consent": "yes"})
        app = create_app(ai)
        logging.disable(logging.WARNING)
        server = uvicorn.Server(uvicorn.Config(app, port=PORT, log_level="error", timeout_keep_alive=120))
        server_thread = threading.Thread(target=server.run, daemon=True)
        server_thread.start()
        while not server.started:
            await asyncio.sleep(0.1)

        print(f"Calling {leads} simulated people, up to {lines} at a time...")
        waits, errors, calls, busiest, start = [], [], [], 0, time.perf_counter()
        ai.start_campaign()
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", timeout=30,
                                     limits=httpx.Limits(max_connections=None)) as web:
            while ai.campaign_running or ai.active_calls():
                while len(calls) < len(placed):
                    calls.append(asyncio.create_task(person(web, ai, placed[len(calls)], waits, errors)))
                busiest = max(busiest, ai.active_calls())
                await asyncio.sleep(0.1)
            await asyncio.gather(*calls)
        took = time.perf_counter() - start
        while ai.db.one("SELECT 1 FROM tasks WHERE status IN ('pending','running')"):
            await asyncio.sleep(0.2)
        server.should_exit = True
        server_thread.join(10)
        ai.stop_worker()
        waits.sort()
        results = Counter(r["outcome"] for r in ai.db.all("SELECT outcome FROM calls"))
        interested = len(ai.interested_csv().splitlines()) - 1
        print(f"Finished {len(placed)} calls in {took:.0f} s. Busiest moment: {busiest} calls at once.")
        print(f"Reply time, including {CLAUDE_SECONDS} s of simulated thinking: "
              f"typical {waits[len(waits) // 2]:.1f} s, slowest 5% over {waits[int(len(waits) * .95)]:.1f} s.")
        print(f"Outcomes: {dict(results)}\nInterested leads to hand to sales: {interested}. Errors: {len(errors)}")
        twice = ai.db.one("SELECT COUNT(*) - COUNT(DISTINCT lead_id) n FROM calls")["n"]
        print(f"People called twice: {twice}")
        if errors:
            print("First error:", errors[0])


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 50))
