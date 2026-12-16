import base64
import json
import threading
from datetime import datetime
from types import SimpleNamespace

import anthropic
import httpx
import httpx2  # the HTTP library the Claude SDK uses
import pytest
from fastapi.testclient import TestClient
from twilio.request_validator import RequestValidator

from sales_ai import service as service_module
from sales_ai.agent import Agent
from sales_ai.config import Settings, load_settings
from sales_ai.integrations import HubSpot, Phone
from sales_ai.main import create_app
from sales_ai.service import Refused, SalesAI

CAMPAIGN = {"company": "BrightDesk", "agent_name": "Maya", "opening_pitch": "We help support teams.",
            "goal": "Book a demo.", "booking_url": "https://example.com/book", "facts": ["It drafts replies."],
            "email_subject": "Info", "email_body": "Hi {name}, from {company}"}
PHONE = "+12025550101"
H = {"X-Sales-AI": "1"}


class FakeTwilio:
    """Stands in for the Twilio client and records what would have been sent."""
    def __init__(self):
        self.placed, self.texts, self.error = [], [], None
        self.calls = SimpleNamespace(create=self._call)
        self.messages = SimpleNamespace(create=self._text)

    def _call(self, **kw):
        if self.error:
            raise self.error
        self.placed.append(kw)
        return SimpleNamespace(sid="CA1")

    def _text(self, **kw):
        self.texts.append(kw)
        return SimpleNamespace(sid="SM1")


def make(tmp_path, live=False, claude=None, **kw):
    if live:
        kw = {"twilio_sid": "AC1", "twilio_token": "secret", "twilio_number": "+12025550199",
              "public_base_url": "https://demo.example", "admin_password": "pw", "allowed_numbers": [PHONE],
              "call_start_hour": 0, "call_end_hour": 24} | kw
    s = Settings(db_path=str(tmp_path / "t.db"), campaign=CAMPAIGN, run_worker=False, **kw)
    client = None
    if claude:
        client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(claude)))
    phone = Phone(s)
    if live:
        phone.client = FakeTwilio()
    ai = SalesAI(s, agent=Agent(s, client), phone=phone)
    ai.sent = []
    ai.mailer = lambda s, to, subject, body: ai.sent.append((to, body))
    return ai


def claude_says(*decisions, requests=None):
    """A fake Claude server that returns the given JSON replies in order."""
    queue = list(decisions)

    def handler(request):
        if requests is not None:
            requests.append(json.loads(request.content))
        return httpx2.Response(200, json={
            "id": "m", "type": "message", "role": "assistant", "model": "x", "stop_reason": "end_turn",
            "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
            "content": [{"type": "text", "text": json.dumps(queue.pop(0))}]})
    return handler


def decision(reply="Okay.", action="continue", meeting_time="", email=""):
    return {"reply": reply, "action": action, "meeting_time": meeting_time, "email": email}


def add(ai, **kw):
    return ai.save_lead({"name": "Asha Rao", "phone": PHONE, "consent": "yes"} | kw)[0]


# ---- leads ---------------------------------------------------------------
def test_import_merges_duplicates_and_reports_bad_rows(tmp_path):
    ai = make(tmp_path)
    r = ai.import_csv("﻿Name,Phone,Email\nAsha,+12025550101,\nAsha,+1 (202) 555-0101,a@b.co\nBad,12,\n")
    assert (r["added"], r["merged"], len(r["errors"])) == (1, 1, 1)
    assert ai.lead(1)["email"] == "a@b.co"


def test_local_numbers_use_the_default_region(tmp_path):
    assert make(tmp_path).normalize_phone("098765 43210") == "+919876543210"


# ---- conversation --------------------------------------------------------
def test_opening_always_says_it_is_an_ai(tmp_path):
    ai = make(tmp_path)
    call = ai.start_call(add(ai), "demo")
    assert "AI assistant" in ai.turns(call)[0]["text"]


def test_claude_books_a_meeting(tmp_path):
    requests = []
    ai = make(tmp_path, claude=claude_says(
        decision("How do you handle support today?"),
        decision("Booked. Goodbye.", "book_meeting", "Tuesday 3 PM"),
        {"summary": "Agreed to a demo.", "score": 140, "next_step": "Confirm it."}, requests=requests))
    lead = add(ai)
    call = ai.start_call(lead, "demo")
    assert ai.hear(call, 1, "Sure, go on")["source"] == "claude"
    assert ai.hear(call, 2, "Tuesday 3 PM works")["ends_call"] == 1
    ai.run_due_tasks()
    assert ai.lead(lead)["status"] == "meeting"
    assert ai.lead(lead)["score"] == 100  # clamped
    assert ai.db.one("SELECT meeting_time FROM calls")["meeting_time"] == "Tuesday 3 PM"
    assert requests[0]["output_config"]["format"]["type"] == "json_schema"
    assert [m["role"] for m in requests[1]["messages"]] == ["user", "assistant", "user", "assistant", "user"]


def test_meeting_without_a_time_keeps_talking(tmp_path):
    ai = make(tmp_path, claude=claude_says(decision("Great!", "book_meeting")))
    call = ai.start_call(add(ai), "demo")
    assert ai.hear(call, 1, "ok")["ends_call"] == 0


def test_rules_take_over_when_claude_fails(tmp_path):
    ai = make(tmp_path, claude=lambda r: httpx2.Response(529, json={"error": {"type": "overloaded_error", "message": "x"}}))
    call = ai.start_call(add(ai), "demo")
    reply = ai.hear(call, 1, "Yes, tell me more")
    assert reply["source"] == "rules" and reply["text"]


def test_opt_out_never_reaches_claude_and_blocks_future_calls(tmp_path):
    requests = []
    ai = make(tmp_path, claude=claude_says(requests=requests))
    lead = add(ai)
    ai.hear(ai.start_call(lead, "demo"), 1, "Please stop calling me")
    assert requests == [] and ai.lead(lead)["status"] == "do_not_call"
    with pytest.raises(Refused):
        ai.start_call(lead, "demo")


@pytest.mark.parametrize("said, outcome", [
    ("I was away yesterday", ""),          # the old version booked a meeting here
    ("We are closed on Monday", ""),
    ("No thanks, not interested", "not_interested"),
    ("Yes, Tuesday at 3 pm", "meeting"),
    ("Send it to a.b@shop.co.uk", "send_info"),
])
def test_rule_outcomes(tmp_path, said, outcome):
    ai = make(tmp_path)
    call = ai.start_call(add(ai), "demo")
    ai.hear(call, 1, said)
    assert ai.db.one("SELECT outcome FROM calls")["outcome"] == outcome


def test_two_silences_end_the_call(tmp_path):
    ai = make(tmp_path)
    call = ai.start_call(add(ai), "demo")
    assert not ai.hear(call, 1, "")["ends_call"]
    assert ai.hear(call, 2, "")["ends_call"]


def test_repeated_turn_returns_the_same_reply_once(tmp_path):
    ai = make(tmp_path, claude=claude_says(decision("First")))  # a second request would fail
    call = ai.start_call(add(ai), "demo")
    assert ai.hear(call, 1, "hello") == ai.hear(call, 1, "hello")
    assert len(ai.turns(call)) == 3


# ---- calling rules -------------------------------------------------------
@pytest.mark.parametrize("settings, lead, message", [
    ({}, {"consent": "no"}, "consent"),
    ({"allowed_numbers": []}, {}, "ALLOWED_NUMBERS"),
    ({"call_start_hour": 0, "call_end_hour": 0}, {}, "calling hours"),
])
def test_phone_calls_are_blocked(tmp_path, settings, lead, message):
    ai = make(tmp_path, live=True, **settings)
    with pytest.raises(Refused, match=message):
        ai.start_call(add(ai, **lead), "phone")
    assert ai.phone.client.placed == []


def test_calling_hours_use_the_configured_timezone(tmp_path, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 1, 5, 0, tzinfo=__import__("zoneinfo").ZoneInfo("UTC")).astimezone(tz)
    monkeypatch.setattr(service_module, "datetime", Clock)
    assert make(tmp_path, timezone="Asia/Kolkata").within_calling_hours()  # 10:30
    (tmp_path / "b").mkdir()
    assert not make(tmp_path / "b", timezone="UTC").within_calling_hours()


def test_one_active_call_per_lead(tmp_path):
    ai = make(tmp_path, live=True)
    lead = add(ai)
    ai.start_call(lead, "phone")
    with pytest.raises(Refused, match="already"):
        ai.start_call(lead, "phone")
    assert len(ai.phone.client.placed) == 1


def campaign(tmp_path, leads=4, **kw):
    ai = make(tmp_path, live=True, allowed_numbers=["*"], **kw)
    for i in range(leads):
        add(ai, name=f"Lead {i}", phone=f"+1202555010{i}")
    return ai


def test_campaign_fills_every_line_and_no_more(tmp_path):
    ai = campaign(tmp_path, max_concurrent_calls=3)
    add(ai, phone="+12025550109", consent="no")
    assert not ai.dial_next()  # nothing happens until it is started
    ai.start_campaign()
    assert [ai.dial_next() for _ in range(5)] == [True, True, True, False, False]
    ai.finish(1, "not_interested")
    assert ai.dial_next()
    numbers = [c["to"] for c in ai.phone.client.placed]
    assert len(numbers) == len(set(numbers)) == 4 and "+12025550109" not in numbers


def test_campaign_stops_when_everyone_is_called(tmp_path):
    ai = campaign(tmp_path, leads=1)
    ai.start_campaign()
    ai.dial_next()
    ai.dial_next()
    assert ai.campaign_running  # one call is still going
    ai.finish(1, "not_interested")
    ai.dial_next()
    assert not ai.campaign_running


def test_campaign_pauses_after_three_failures(tmp_path):
    ai = campaign(tmp_path)
    ai.phone.client.error = RuntimeError("no balance")
    ai.start_campaign()
    for _ in range(4):
        ai.dial_next()
    assert not ai.campaign_running and "no balance" in ai.pause_reason
    assert len(ai.waiting_leads()) == 1  # the last lead was left alone


def test_lead_is_never_callable_between_ending_and_saving(tmp_path):
    ai = campaign(tmp_path, leads=1)
    call = ai.start_call(1, "phone")
    seen, stop = [], threading.Event()

    def watch():  # what the dialler sees while the call is being closed
        while not stop.is_set():
            seen.extend(ai.waiting_leads())
    watcher = threading.Thread(target=watch)
    watcher.start()
    for _ in range(150):
        ai.finish(call, "not_interested")
        with ai.db.connect() as c:  # put it back on the phone
            c.execute("UPDATE leads SET status='new', next_attempt_at=0")
            c.execute("UPDATE calls SET status='active'")
    stop.set()
    watcher.join()
    assert seen == []


def test_interested_export(tmp_path):
    ai = make(tmp_path)
    for i, said in enumerate(["not interested", "Yes, Tuesday at 3 pm", "email it to a@b.co"]):
        ai.hear(ai.start_call(add(ai, name=f"Lead {i}", phone=f"+1202555010{i}", company="=1+1"), "demo"), 1, said)
    ai.run_due_tasks()
    rows = ai.interested_csv().splitlines()
    assert len(rows) == 3 and rows[1].startswith("Lead 1,'=1+1") and "Lead 0" not in "".join(rows)


def test_unanswered_lead_is_retried_then_given_up(tmp_path):
    ai = make(tmp_path, live=True, max_attempts=2)
    lead = add(ai)
    ai.finish(ai.start_call(lead, "phone"), "no_answer")
    assert ai.lead(lead)["status"] == "retry"
    ai.finish(ai.start_call(lead, "phone"), "no_answer")
    assert ai.lead(lead)["status"] == "unreachable"


def test_failed_dial_frees_the_lead(tmp_path):
    ai = make(tmp_path, live=True)
    ai.phone.client.error = RuntimeError("no balance")
    lead = add(ai)
    with pytest.raises(Refused, match="no balance"):
        ai.start_call(lead, "phone")
    assert not ai.db.one("SELECT 1 FROM calls WHERE status='active'")


# ---- follow-up tasks -----------------------------------------------------
def test_phone_meeting_sends_one_text_and_demo_sends_none(tmp_path):
    ai = make(tmp_path, live=True)
    lead = add(ai)
    for channel, expected in (("demo", 0), ("phone", 1)):
        call = ai.start_call(lead, channel)
        ai.hear(call, 1, "Yes, Tuesday at 3 pm")
        ai.finish(call, "meeting")  # duplicate webhook
        ai.run_due_tasks()
        ai.run_due_tasks()
        assert len(ai.phone.client.texts) == expected


def test_email_goes_to_the_address_given_on_the_call(tmp_path):
    ai = make(tmp_path, live=True, smtp_host="smtp", smtp_from="me@x.co")
    ai.hear(ai.start_call(add(ai), "phone"), 1, "Send it to asha@shop.co")
    ai.run_due_tasks()
    assert ai.sent == [("asha@shop.co", "Hi Asha, from BrightDesk")]


def test_rate_limit_waits_then_succeeds(tmp_path, monkeypatch):
    seen = []

    def hubspot(request):
        seen.append((request.method, request.url.path))
        if len(seen) == 1:
            return httpx.Response(429, headers={"retry-after": "30"})
        if request.url.path.endswith("/search"):
            return httpx.Response(200, json={"results": []})
        return httpx.Response(201, json={"id": "77"})
    ai = make(tmp_path)
    ai.hubspot = HubSpot("t", httpx.MockTransport(hubspot))
    ai.finish(ai.start_call(add(ai), "demo"), "no_outcome")
    ai.run_due_tasks()  # summary
    ai.run_due_tasks()  # CRM, rate limited
    task = ai.db.one("SELECT * FROM tasks WHERE kind='crm'")
    clock = service_module.now()
    assert task["status"] == "pending" and 25 < task["run_at"] - clock <= 30
    monkeypatch.setattr(service_module, "now", lambda: clock + 31)
    ai.run_due_tasks()
    assert ai.lead(1)["crm_id"] == "77"
    assert seen[-1] == ("POST", "/crm/v3/objects/notes")


def test_task_gives_up_after_five_attempts_and_can_be_retried(tmp_path, monkeypatch):
    ai = make(tmp_path)
    ai.agent.summarize = lambda *a: 1 / 0
    ai.finish(ai.start_call(add(ai), "demo"), "no_outcome")
    for i in range(7):
        monkeypatch.setattr(service_module, "now", lambda i=i: 9e9 + i * 1000)
        ai.run_due_tasks()
    task = ai.db.one("SELECT * FROM tasks WHERE kind='summarize'")
    assert (task["status"], task["attempts"]) == ("failed", 5)
    ai.retry_task(task["id"])
    assert ai.db.one("SELECT status FROM tasks WHERE kind='summarize'")["status"] == "pending"


def test_interrupted_text_is_not_sent_again(tmp_path):
    ai = make(tmp_path, live=True)
    ai.hear(ai.start_call(add(ai), "phone"), 1, "Yes, Tuesday at 3 pm")
    ai.db.run("UPDATE tasks SET status='running', run_at=1")  # the app stopped mid-task
    ai.clean_up()
    ai.run_due_tasks()
    assert ai.phone.client.texts == []
    assert ai.db.one("SELECT status FROM tasks WHERE kind='sms'")["status"] == "failed"
    assert ai.db.one("SELECT status FROM tasks WHERE kind='summarize'")["status"] == "done"


# ---- web app -------------------------------------------------------------
def signed(web, path, form, token="secret"):
    sig = RequestValidator(token).compute_signature("https://demo.example" + path, form)
    return web.post(path, data=form, headers={"X-Twilio-Signature": sig})


def test_full_phone_call_through_webhooks(tmp_path):
    ai = make(tmp_path, live=True)
    web = TestClient(create_app(ai))
    call = ai.start_call(add(ai), "phone")
    first = signed(web, f"/twilio/answer?call_id={call}", {"CallSid": "CA1"})
    assert first.status_code == 200 and "AI assistant" in first.text and "<Gather" in first.text
    assert 'voice="Google.en-US-Chirp3-HD-Aoede"' in first.text
    last = signed(web, f"/twilio/turn?call_id={call}&n=1", {"SpeechResult": "Yes, Tuesday at 3 pm"})
    assert "<Hangup" in last.text
    signed(web, f"/twilio/status?call_id={call}", {"CallStatus": "completed", "CallDuration": "42"})
    row = ai.db.one("SELECT * FROM calls")
    assert (row["outcome"], row["duration"]) == ("meeting", 42)


def test_unsigned_webhooks_are_rejected(tmp_path):
    ai = make(tmp_path, live=True)
    web = TestClient(create_app(ai))
    call = ai.start_call(add(ai), "phone")
    assert signed(web, f"/twilio/answer?call_id={call}", {}, token="wrong").status_code == 403


def test_dashboard_needs_password_and_header(tmp_path):
    web = TestClient(create_app(make(tmp_path, live=True)))
    auth = {"Authorization": "Basic " + base64.b64encode(b"x:pw").decode()}
    assert web.get("/").status_code == 401
    assert web.get("/", headers=auth).status_code == 200
    body = {"name": "A", "phone": PHONE}
    assert web.post("/api/leads", json=body, headers=auth).status_code == 403
    assert web.post("/api/leads", json=body, headers=auth | H).status_code == 200


def test_demo_call_through_the_api(tmp_path):
    web = TestClient(create_app(make(tmp_path)))
    lead = web.post("/api/leads", json={"name": "A B", "phone": PHONE}, headers=H).json()["id"]
    call = web.post(f"/api/leads/{lead}/demo", headers=H).json()["call_id"]
    assert web.post(f"/api/calls/{call}/say", json={"n": 1, "text": "not interested"}, headers=H).json()["ends_call"]
    assert web.get(f"/api/leads/{lead}").json()["calls"][0]["outcome"] == "not_interested"
    assert web.post(f"/api/leads/{lead}/call", headers=H).status_code == 409


def test_public_url_requires_a_password():
    with pytest.raises(RuntimeError, match="ADMIN_PASSWORD"):
        Settings(public_base_url="https://x.example").validate()


def test_shipped_campaign_loads(monkeypatch):
    for name in ("PUBLIC_BASE_URL", "CAMPAIGN_FILE"):
        monkeypatch.setenv(name, "")
    assert load_settings().campaign["facts"]
