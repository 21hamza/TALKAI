"""The core logic: leads, conversations, follow-up tasks and the background worker."""
import csv
import hashlib
import hmac
import html
import io
import logging
import secrets
import sqlite3
import threading
from datetime import datetime
from zoneinfo import ZoneInfo

import phonenumbers

from .agent import Agent, Decision
from .config import Settings
from .db import Database, now
from .integrations import HubSpot, Phone, send_email

log = logging.getLogger(__name__)

# Call outcome -> what happens to the lead
LEAD_STATUS = {"meeting": "meeting", "send_info": "nurture", "not_interested": "lost",
               "do_not_call": "do_not_call"}
ACTION_OUTCOME = {"book_meeting": "meeting", "send_info": "send_info", "close": "not_interested",
                  "do_not_call": "do_not_call"}
CALLABLE = ("new", "retry")
MAX_TASK_ATTEMPTS = 5
TASK_WORKERS = 4
DAY = 86400


class Refused(Exception):
    """The request is valid but the rules don't allow it. The message is shown to the user."""


class SalesAI:
    def __init__(self, settings: Settings, db: Database | None = None, agent: Agent | None = None,
                 phone: Phone | None = None, hubspot: HubSpot | None = None, mailer=send_email):
        self.s = settings
        self.db = db or Database(settings.db_path)
        self.agent = agent or Agent(settings)
        self.phone = phone or Phone(settings)
        self.hubspot = hubspot or (HubSpot(settings.hubspot_token) if settings.hubspot_token else None)
        self.mailer = mailer
        self._live_key = secrets.token_bytes(32)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.campaign_running = settings.auto_dial
        self.pause_reason = ""
        self._dial_failures = 0

    # ---- leads -----------------------------------------------------------
    def normalize_phone(self, raw: str) -> str:
        try:
            number = phonenumbers.parse(raw, self.s.default_region)
        except phonenumbers.NumberParseException:
            raise Refused(f"'{raw}' is not a phone number") from None
        if not phonenumbers.is_possible_number(number):
            raise Refused(f"'{raw}' is not a valid phone number")
        return phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.E164)

    def save_lead(self, data: dict) -> tuple[int, bool]:
        """Add a lead, or fill in gaps on the existing one with the same number."""
        v = {k: str(data.get(k) or "").strip() for k in ("name", "company", "title", "phone", "email", "notes")}
        if not v["name"]:
            raise Refused("Name is required")
        v["phone"] = self.normalize_phone(v["phone"])
        consent = str(data.get("consent") or "").strip().lower() in {"1", "true", "yes", "y"}
        existing = self.db.one("SELECT * FROM leads WHERE phone = ?", v["phone"])
        if existing:
            merged = {k: v[k] or existing[k] for k in v}
            self.db.run("UPDATE leads SET name=?, company=?, title=?, email=?, notes=?, consent=MAX(consent, ?) WHERE id=?",
                        merged["name"], merged["company"], merged["title"], merged["email"], merged["notes"],
                        int(consent), existing["id"])
            return existing["id"], False
        return self.db.insert(
            "INSERT INTO leads (name, company, title, phone, email, notes, consent, created_at) VALUES (?,?,?,?,?,?,?,?)",
            v["name"], v["company"], v["title"], v["phone"], v["email"], v["notes"], int(consent), now()), True

    def import_csv(self, text: str) -> dict:
        result = {"added": 0, "merged": 0, "errors": []}
        for i, row in enumerate(csv.DictReader(io.StringIO(text.lstrip("﻿"))), start=2):
            try:
                _, added = self.save_lead({(k or "").strip().lower(): v for k, v in row.items()})
                result["added" if added else "merged"] += 1
            except Refused as e:
                result["errors"].append(f"Row {i}: {e}")
        return result

    def lead(self, lead_id: int) -> dict:
        lead = self.db.one("SELECT * FROM leads WHERE id = ?", lead_id)
        if not lead:
            raise Refused("Lead not found")
        return lead

    # ---- starting a call -------------------------------------------------
    def start_call(self, lead_id: int, channel: str) -> int:
        lead = self.lead(lead_id)
        if lead["status"] == "do_not_call":
            raise Refused("This person asked not to be called")
        if channel == "phone":
            self._check_phone_rules(lead)
        try:
            call_id = self.db.insert("INSERT INTO calls (lead_id, channel, started_at) VALUES (?,?,?)",
                                     lead_id, channel, now())
        except sqlite3.IntegrityError:
            raise Refused("This lead is already on a call") from None
        self._add_turn(call_id, 0, "agent", " ".join(self.agent.opening(lead)), "script")
        if channel == "phone":
            self.db.run("UPDATE leads SET attempts = attempts + 1 WHERE id = ?", lead_id)
            try:
                # Not retried automatically: after a timeout the call may already be
                # ringing, and dialling again would call the person twice.
                sid = self.phone.place_call(lead["phone"], call_id)
            except Exception as e:
                log.error("Could not place call %s: %s", call_id, e)
                self.finish(call_id, "failed")
                raise Refused(f"Twilio could not place the call: {e}") from e
            self.db.run("UPDATE calls SET twilio_sid = ? WHERE id = ?", sid, call_id)
        return call_id

    def _check_phone_rules(self, lead: dict) -> None:
        s = self.s
        if not s.phone_enabled:
            raise Refused("Phone calls are not set up. Add the Twilio settings to .env")
        if not lead["consent"]:
            raise Refused("No consent recorded for this lead")
        if "*" not in s.allowed_numbers and lead["phone"] not in s.allowed_numbers:
            raise Refused(f"{lead['phone']} is not in ALLOWED_NUMBERS")
        if not self.within_calling_hours():
            raise Refused(f"Outside calling hours ({s.call_start_hour}:00 to {s.call_end_hour}:00 {s.timezone})")

    def within_calling_hours(self) -> bool:
        return self.s.call_start_hour <= datetime.now(ZoneInfo(self.s.timezone)).hour < self.s.call_end_hour

    # ---- the conversation ------------------------------------------------
    def turns(self, call_id: int) -> list[dict]:
        return self.db.all("SELECT * FROM turns WHERE call_id = ? ORDER BY n, role DESC", call_id)

    def _add_turn(self, call_id, n, role, text, source="", ends=False) -> bool:
        return self.db.run(
            "INSERT OR IGNORE INTO turns (call_id, n, role, text, source, ends_call, created_at) VALUES (?,?,?,?,?,?,?)",
            call_id, n, role, text, source, int(ends), now()) == 1

    def hear(self, call_id: int, n: int, text: str) -> dict | None:
        """Process what the prospect said in turn n and return the agent's reply turn.

        Turn numbers make this safe to repeat: if Twilio sends the same turn twice,
        the second request gets the stored reply (or None while it is being written).
        """
        call = self.db.one("SELECT * FROM calls WHERE id = ?", call_id)
        if not call:
            raise Refused("Call not found")
        if call["status"] != "active" or not self._add_turn(call_id, n, "prospect", text.strip()):
            return self.db.one("SELECT * FROM turns WHERE call_id=? AND n=? AND role='agent'", call_id, n)

        lead, turns = self.lead(call["lead_id"]), self.turns(call_id)
        outcome, d = "", None
        if not text.strip():
            reply, outcome = self.after_silence(n, turns)
            source = "script"
        else:
            d = self.agent.decide(lead, turns)
            reply, source, outcome = d.reply, d.source, ACTION_OUTCOME.get(d.action, "")
            if d.email:
                self.db.run("UPDATE leads SET email = ? WHERE id = ?", d.email, lead["id"])
            if not outcome and n >= self.s.max_turns:
                reply = "I don't want to take up more of your time. A colleague will follow up. Goodbye."
                source, outcome = "script", "no_outcome"
        self._add_turn(call_id, n, "agent", reply, source, bool(outcome))
        if outcome:
            self.finish(call_id, outcome, d.meeting_time if d else "")
        return self.db.one("SELECT * FROM turns WHERE call_id=? AND n=? AND role='agent'", call_id, n)

    @staticmethod
    def after_silence(n: int, turns: list[dict]) -> tuple[str, str]:
        if any(t["n"] == n - 1 and t["role"] == "prospect" and not t["text"] for t in turns):
            return "I can't hear you, so I'll try another time. Goodbye.", "no_outcome"
        return "Sorry, I didn't catch that. Could you say it again?", ""

    # ---- live conversation (used by live.py) ------------------------------
    def live_token(self, call_id: int) -> str:
        """Part of the WebSocket address, so only Twilio or the dashboard can join a call."""
        return hmac.new(self._live_key, str(call_id).encode(), hashlib.sha256).hexdigest()

    def call(self, call_id: int) -> dict | None:
        return self.db.one("SELECT * FROM calls WHERE id = ?", call_id)

    def save_prospect(self, call_id: int, n: int, text: str) -> None:
        self.db.run("INSERT INTO turns (call_id, n, role, text, created_at) VALUES (?,?,'prospect',?,?) "
                    "ON CONFLICT (call_id, n, role) DO UPDATE SET text = excluded.text", call_id, n, text, now())

    def save_reply(self, call_id: int, n: int, text: str, source: str, ends: bool, interrupted: bool) -> None:
        self.db.run("INSERT INTO turns (call_id, n, role, text, source, ends_call, interrupted, created_at) "
                    "VALUES (?,?,'agent',?,?,?,?,?) ON CONFLICT (call_id, n, role) DO UPDATE SET "
                    "text = excluded.text, ends_call = excluded.ends_call, interrupted = excluded.interrupted",
                    call_id, n, text, source, int(ends), int(interrupted), now())

    def apply_decision(self, call_id: int, lead_id: int, n: int, d: Decision) -> str:
        """Save what was decided straight away, so it survives the prospect hanging up mid-goodbye."""
        outcome = ACTION_OUTCOME.get(d.action, "")
        if d.mood:
            self.db.run("UPDATE turns SET mood = ? WHERE call_id=? AND n=? AND role='prospect'", d.mood, call_id, n)
        if d.email:
            self.db.run("UPDATE leads SET email = ? WHERE id = ?", d.email, lead_id)
        if outcome:
            self.set_pending(call_id, outcome, d.meeting_time if outcome == "meeting" else "")
        return outcome

    def set_pending(self, call_id: int, outcome: str, meeting_time: str = "") -> None:
        self.db.run("UPDATE calls SET pending_outcome=?, meeting_time=? WHERE id=? AND status='active'",
                    outcome, meeting_time, call_id)

    def finish(self, call_id: int, outcome: str, meeting_time: str = "", duration: int | None = None) -> None:
        """End a call once, however many times this is called.

        The call, the lead and the follow-ups change in one transaction. Otherwise the
        dialler could see a lead whose call has ended but whose result isn't saved yet,
        and phone them again.
        """
        with self.db.connect() as c:
            if duration is not None:
                c.execute("UPDATE calls SET duration = ? WHERE id = ?", (duration, call_id))
            if outcome in ("no_outcome", "failed"):
                # They may have hung up, or the line dropped, after something was already agreed.
                agreed = c.execute("SELECT pending_outcome FROM calls WHERE id=?", (call_id,)).fetchone()
                spoke = c.execute("SELECT 1 FROM turns WHERE call_id=? AND role='prospect'", (call_id,)).fetchone()
                outcome = (agreed and agreed["pending_outcome"]) or ("no_outcome" if spoke else outcome)
            ended = c.execute("UPDATE calls SET status='ended', outcome=?, ended_at=?, "
                              "meeting_time=COALESCE(NULLIF(?, ''), meeting_time) WHERE id=? AND status='active'",
                              (outcome, now(), meeting_time, call_id)).rowcount
            if not ended:
                return
            lead = c.execute("SELECT l.id, l.attempts FROM leads l JOIN calls c ON c.lead_id=l.id WHERE c.id=?",
                             (call_id,)).fetchone()
            status = LEAD_STATUS.get(outcome) or ("unreachable" if lead["attempts"] >= self.s.max_attempts else "retry")
            c.execute("UPDATE leads SET status = ?, next_attempt_at = ? WHERE id = ?", (status, now() + DAY, lead["id"]))
            if outcome == "failed":
                return  # the call never connected, so there is nothing to follow up
            kinds = ["summarize", "crm"] + {"meeting": ["sms"], "send_info": ["email"]}.get(outcome, [])
            for kind in kinds:
                c.execute("INSERT OR IGNORE INTO tasks (call_id, kind) VALUES (?, ?)", (call_id, kind))

    # ---- follow-up tasks -------------------------------------------------
    def run_due_tasks(self) -> int:
        done = 0
        # The CRM note includes the summary, so it waits until that task has finished or given up.
        due = self.db.all("""SELECT * FROM tasks t WHERE status='pending' AND run_at <= ? AND NOT (kind='crm' AND EXISTS
            (SELECT 1 FROM tasks s WHERE s.call_id=t.call_id AND s.kind='summarize' AND s.status IN ('pending','running')))
            ORDER BY id LIMIT 20""", now())
        for task in due:
            # Claiming the row first means two workers can never run the same task.
            if not self.db.run("UPDATE tasks SET status='running', attempts=attempts+1, run_at=? "
                               "WHERE id=? AND status='pending'", now(), task["id"]):
                continue
            attempt = task["attempts"] + 1
            try:
                status, detail = self._run_task(task)
                run_at = now()
            except Exception as e:
                detail = f"{type(e).__name__}: {e}"[:300]
                status = "failed" if attempt >= MAX_TASK_ATTEMPTS else "pending"
                run_at = now() + self._retry_delay(e, attempt)
                log.warning("Task %s (%s) attempt %s failed: %s", task["id"], task["kind"], attempt, detail)
            self.db.run("UPDATE tasks SET status=?, detail=?, run_at=? WHERE id=?", status, detail, run_at, task["id"])
            done += 1
        return done

    @staticmethod
    def _retry_delay(error: Exception, attempt: int) -> float:
        """Use the wait the service asks for when rate limited, otherwise back off: 10s, 20s, 40s..."""
        response = getattr(error, "response", None)
        wait = response.headers.get("retry-after", "") if response is not None else ""
        return float(wait) if wait.isdigit() else 10 * 2 ** (attempt - 1)

    def _run_task(self, task: dict) -> tuple[str, str]:
        call = self.db.one("SELECT * FROM calls WHERE id = ?", task["call_id"])
        lead = self.lead(call["lead_id"])
        c, kind = self.s.campaign, task["kind"]
        if kind == "summarize":
            r = self.agent.summarize(lead, call, self.turns(call["id"]))
            self.db.run("UPDATE calls SET summary = ? WHERE id = ?", r["summary"], call["id"])
            self.db.run("UPDATE leads SET score = ?, next_step = ? WHERE id = ?", r["score"], r["next_step"], lead["id"])
            return "done", "Summary and score saved"
        if kind == "crm":
            if not self.hubspot:
                return "skipped", "HubSpot is not connected"
            contact_id = self.hubspot.upsert_contact(lead)
            self.db.run("UPDATE leads SET crm_id = ? WHERE id = ?", contact_id, lead["id"])
            note = (f"Sales AI {call['channel']} call: {call['outcome'].replace('_', ' ')}\n{call['summary']}\n"
                    f"Score: {lead['score']}. Next step: {lead['next_step']}")
            self.hubspot.add_note(contact_id, html.escape(note).replace("\n", "<br>"), int(call["ended_at"] * 1000))
            return "done", f"HubSpot contact {contact_id}"
        if call["channel"] == "demo":
            return "skipped", "Demo call, so nothing was sent"
        if kind == "sms":
            if not c.get("booking_url"):
                return "skipped", "No booking_url in campaign.toml"
            self.phone.send_sms(lead["phone"], f"Thanks for speaking with {c['company']}. "
                                f"Confirm your demo ({call['meeting_time']}) here: {c['booking_url']}")
            return "done", "Booking link sent"
        if kind == "email":
            if not self.s.email_enabled:
                return "skipped", "Email is not connected"
            self.mailer(self.s, lead["email"], c["email_subject"],
                        c["email_body"].format(name=lead["name"].split()[0], company=c["company"]))
            return "done", f"Sent to {lead['email']}"
        raise ValueError(f"Unknown task {kind}")

    def retry_task(self, task_id: int) -> None:
        if not self.db.run("UPDATE tasks SET status='pending', attempts=0, run_at=0 WHERE id=? AND status='failed'", task_id):
            raise Refused("Only failed tasks can be retried")

    # ---- campaign: many calls at once ------------------------------------
    def start_campaign(self) -> None:
        if not self.s.phone_enabled:
            raise Refused("Phone calls are not set up. Add the Twilio settings to .env")
        if not self.within_calling_hours():
            raise Refused(f"Outside calling hours ({self.s.call_start_hour}:00 to {self.s.call_end_hour}:00 {self.s.timezone})")
        if not self.waiting_leads():
            raise Refused("No leads are ready to call. Check consent, ALLOWED_NUMBERS and retry times")
        self.pause_reason, self._dial_failures, self.campaign_running = "", 0, True

    def pause_campaign(self, reason: str = "") -> None:
        """Stops new calls. Calls already in progress finish normally."""
        self.campaign_running, self.pause_reason = False, reason

    def waiting_leads(self) -> list[int]:
        rows = self.db.all(
            "SELECT id, phone FROM leads l WHERE status IN (?,?) AND consent=1 AND next_attempt_at <= ? AND attempts < ? "
            "AND NOT EXISTS (SELECT 1 FROM calls c WHERE c.lead_id=l.id AND c.status='active') "
            "ORDER BY score DESC, id", *CALLABLE, now(), self.s.max_attempts)
        allowed = self.s.allowed_numbers
        return [r["id"] for r in rows if "*" in allowed or r["phone"] in allowed]

    def active_calls(self) -> int:
        return self.db.one("SELECT COUNT(*) n FROM calls WHERE status='active' AND channel='phone'")["n"]

    def dial_next(self) -> bool:
        """Start one call if the campaign is running and a line is free."""
        if not (self.campaign_running and self.s.phone_enabled and self.within_calling_hours()):
            return False
        if self.active_calls() >= self.s.max_concurrent_calls:
            return False
        waiting = self.waiting_leads()
        if not waiting:
            if not self.active_calls():
                self.pause_campaign("Every lead that can be called has been called")
            return False
        try:
            self.start_call(waiting[0], "phone")
        except Refused as e:
            # Three failures in a row usually means a wrong setting or an empty Twilio
            # balance, so stop instead of failing through the whole list.
            self._dial_failures += 1
            log.warning("Dial failed for lead %s: %s", waiting[0], e)
            if self._dial_failures >= 3:
                self.pause_campaign(f"Paused after 3 failed calls in a row. {e}"[:300])
            return False
        self._dial_failures = 0
        return True

    # ---- background work -------------------------------------------------
    def clean_up(self) -> None:
        for call in self.db.all("SELECT id FROM calls WHERE status='active' AND started_at < ?", now() - 1800):
            self.finish(call["id"], "no_outcome")  # Twilio's final webhook never arrived
        # A task left running means the app stopped halfway. Summaries and CRM updates can
        # run again; a message might already have been sent, so a person decides.
        self.db.run("UPDATE tasks SET status='pending' WHERE status='running' AND run_at < ? "
                    "AND kind IN ('summarize','crm')", now() - 300)
        self.db.run("UPDATE tasks SET status='failed', detail='Interrupted. Check whether it was sent before retrying' "
                    "WHERE status='running' AND run_at < ?", now() - 300)

    def start_worker(self) -> None:
        """Dialling, follow-ups and clean-up run separately, so a slow summary never delays a call."""
        def every(seconds: float, job) -> None:
            def loop():
                while not self._stop.wait(seconds):
                    try:
                        job()
                    except Exception:
                        log.exception("Worker error")
            thread = threading.Thread(target=loop, name=job.__name__, daemon=True)
            thread.start()
            self._threads.append(thread)

        every(1 / self.s.calls_per_second, self.dial_next)
        every(30, self.clean_up)
        for _ in range(TASK_WORKERS):  # safe because each task is claimed before it runs
            every(1, self.run_due_tasks)

    def stop_worker(self) -> None:
        """Let work in progress finish before the app closes."""
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=10)

    # ---- results ---------------------------------------------------------
    def interested_csv(self) -> str:
        """The leads worth a salesperson's time, best first."""
        rows = self.db.all("""SELECT l.name, l.company, l.title, l.phone, l.email, l.status, l.score, l.next_step,
            (SELECT meeting_time FROM calls c WHERE c.lead_id=l.id AND c.status='ended' ORDER BY c.id DESC LIMIT 1) meeting_time,
            (SELECT summary FROM calls c WHERE c.lead_id=l.id AND c.status='ended' ORDER BY c.id DESC LIMIT 1) summary
            FROM leads l WHERE l.status IN ('meeting','nurture') ORDER BY l.status='meeting' DESC, l.score DESC""")
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["name", "company", "title", "phone", "email", "status", "score", "next_step", "meeting_time", "summary"])
        for r in rows:
            # Excel runs cells that start with these characters as formulas, so make them plain text.
            w.writerow([f"'{v}" if isinstance(v, str) and v[:1] in "=+-@\t\r" and v else v for v in r.values()])
        return "\ufeff" + out.getvalue()
