"""Web app: dashboard, JSON API and Twilio webhooks."""
import logging
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

import anyio.to_thread
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field

from .config import load_settings
from .live import LiveCall
from .service import Refused, SalesAI

STATIC = Path(__file__).parent / "static"


class LeadIn(BaseModel):
    name: str = Field(max_length=120)
    phone: str = Field(max_length=40)
    company: str = Field("", max_length=120)
    title: str = Field("", max_length=120)
    email: str = Field("", max_length=200)
    notes: str = Field("", max_length=1000)
    consent: bool = False


class CsvIn(BaseModel):
    csv: str = Field(max_length=2_000_000)


def create_app(service: SalesAI | None = None) -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ai = service or SalesAI(load_settings())

    @asynccontextmanager
    async def lifespan(_):
        # Each conversation turn holds a thread while Claude answers; the default of 40 is too few.
        anyio.to_thread.current_default_thread_limiter().total_tokens = 40 + ai.s.max_concurrent_calls
        if ai.s.run_worker:
            ai.start_worker()
        yield
        ai.stop_worker()

    app = FastAPI(title="Sales AI", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.ai = ai
    basic = HTTPBasic(auto_error=False)

    @app.exception_handler(Refused)
    def refused(_, e: Refused):
        return JSONResponse({"detail": str(e)}, status_code=409)

    def require_admin(request: Request, login: HTTPBasicCredentials | None = Depends(basic)):
        password = ai.s.admin_password
        if password and not (login and secrets.compare_digest(login.password.encode(), password.encode())):
            raise HTTPException(401, "Password required", {"WWW-Authenticate": "Basic"})
        # A custom header can't be added by another website, which blocks cross-site requests.
        if request.method != "GET" and request.headers.get("x-sales-ai") != "1":
            raise HTTPException(403, "Missing X-Sales-AI header")

    admin = APIRouter(dependencies=[Depends(require_admin)])

    @app.get("/health")
    def health():
        ai.db.one("SELECT 1")
        return {"status": "ok"}

    @admin.get("/")
    def dashboard():
        return FileResponse(STATIC / "index.html")

    @admin.get("/api/state")
    def state():
        return {
            "company": ai.s.campaign["company"],
            "connected": {"Claude": bool(ai.agent.client), "Phone": ai.s.phone_enabled,
                          "Live phone conversation": ai.s.phone_enabled and ai.s.live_conversation,
                          "HubSpot": bool(ai.hubspot), "Email": ai.s.email_enabled},
            "leads": ai.db.all("SELECT * FROM leads ORDER BY status='do_not_call', score IS NULL, score DESC, id"),
            "stats": ai.db.one("""SELECT COUNT(*) calls, COALESCE(SUM(outcome='meeting'),0) meetings,
                COALESCE(SUM(EXISTS(SELECT 1 FROM turns t WHERE t.call_id=calls.id AND t.role='prospect' AND t.text<>'')),0)
                conversations FROM calls WHERE status='ended'"""),
            "campaign": {"running": ai.campaign_running, "active": ai.active_calls(), "lines": ai.s.max_concurrent_calls,
                         "waiting": len(ai.waiting_leads()), "message": ai.pause_reason},
            "failed_tasks": ai.db.one("SELECT COUNT(*) n FROM tasks WHERE status='failed'")["n"],
        }

    @admin.get("/api/leads/{lead_id}")
    def lead_detail(lead_id: int):
        calls = ai.db.all("SELECT * FROM calls WHERE lead_id = ? ORDER BY id DESC", lead_id)
        for call in calls:
            call["turns"] = ai.turns(call["id"])
            if call["status"] == "active" and call["channel"] == "demo":
                call["live_token"] = ai.live_token(call["id"])
            call["tasks"] = ai.db.all("SELECT * FROM tasks WHERE call_id = ? ORDER BY id", call["id"])
        return {"lead": ai.lead(lead_id), "calls": calls}

    @admin.post("/api/campaign/start")
    def start_campaign():
        ai.start_campaign()
        return {"ok": True}

    @admin.post("/api/campaign/pause")
    def pause_campaign():
        ai.pause_campaign()
        return {"ok": True}

    @admin.get("/api/interested.csv")
    def interested():
        return Response(ai.interested_csv(), media_type="text/csv",
                        headers={"Content-Disposition": "attachment; filename=interested_leads.csv"})

    @admin.post("/api/leads")
    def add_lead(lead: LeadIn):
        lead_id, added = ai.save_lead(lead.model_dump())
        return {"id": lead_id, "added": added}

    @admin.post("/api/leads/import")
    def import_leads(body: CsvIn):
        return ai.import_csv(body.csv)

    @admin.post("/api/leads/{lead_id}/demo")
    def demo_call(lead_id: int):
        return {"call_id": ai.start_call(lead_id, "demo")}

    @admin.post("/api/leads/{lead_id}/call")
    def phone_call(lead_id: int):
        return {"call_id": ai.start_call(lead_id, "phone")}

    @admin.post("/api/calls/{call_id}/hangup")
    def hang_up(call_id: int):
        call = ai.db.one("SELECT channel FROM calls WHERE id = ?", call_id)
        if not call or call["channel"] != "demo":
            raise Refused("Only demo calls can be ended here")
        ai.finish(call_id, "no_outcome")
        return {"ok": True}

    @admin.post("/api/tasks/{task_id}/retry")
    def retry(task_id: int):
        ai.retry_task(task_id)
        return {"ok": True}

    app.include_router(admin)

    # ---- live conversation, for Twilio and the browser demo --------------
    connected: set[int] = set()

    @app.websocket("/live/{call_id}/{token}")
    async def live(ws: WebSocket, call_id: int, token: str):
        call = ai.call(call_id) if secrets.compare_digest(token.encode(), ai.live_token(call_id).encode()) else None
        if not call or call["status"] != "active" or call_id in connected:
            await ws.close(1008)
            return
        connected.add(call_id)
        try:
            await ws.accept()
            await LiveCall(ai, call, ws.send_json).run(ws.iter_text())
        finally:
            connected.discard(call_id)

    # ---- Twilio ----------------------------------------------------------
    async def twilio_form(request: Request) -> dict:
        """Reject anything not signed by Twilio with our auth token."""
        if not ai.s.phone_enabled:
            raise HTTPException(404)
        form = dict(await request.form())
        url = ai.s.public_base_url + request.url.path + (f"?{request.url.query}" if request.url.query else "")
        if not ai.phone.is_from_twilio(url, form, request.headers.get("x-twilio-signature", "")):
            raise HTTPException(403, "Invalid Twilio signature")
        return form

    def twiml(body: str) -> Response:
        return Response(body, media_type="application/xml")

    @app.post("/twilio/answer")
    def answer(call_id: int, form: dict = Depends(twilio_form)):
        if ai.s.live_conversation:
            return twiml(ai.phone.live(call_id, ai.live_token(call_id)))
        return twiml(ai.phone.say_and_listen(ai.turns(call_id)[0]["text"], call_id, 1))

    @app.post("/twilio/turn")
    def turn(call_id: int, n: int, form: dict = Depends(twilio_form)):
        reply = ai.hear(call_id, n, form.get("SpeechResult", ""))
        if reply is None:
            return twiml(ai.phone.wait_for(call_id, n))
        if reply["ends_call"]:
            return twiml(ai.phone.say_and_hang_up(reply["text"]))
        return twiml(ai.phone.say_and_listen(reply["text"], call_id, n + 1))

    @app.post("/twilio/live-ended")
    def live_ended(call_id: int, form: dict = Depends(twilio_form)):
        """Conversation Relay has finished. If it broke, carry on the simple way instead of hanging up."""
        call, turns = ai.call(call_id), ai.turns(call_id)
        broke = form.get("ErrorCode") or form.get("SessionStatus") == "failed"
        if call and call["status"] == "active" and broke and not call["pending_outcome"]:
            logging.getLogger(__name__).error("Conversation Relay failed on call %s: %s %s", call_id,
                                              form.get("ErrorCode"), form.get("ErrorMessage"))
            n = max(t["n"] for t in turns) + 1
            text = turns[0]["text"] if n == 1 else "Sorry, the line dropped for a second. Could you say that again?"
            return twiml(ai.phone.say_and_listen(text, call_id, n))
        ai.finish(call_id, "no_outcome")
        return twiml(ai.phone.hang_up())

    @app.post("/twilio/status")
    def status(call_id: int, form: dict = Depends(twilio_form)):
        outcome = {"completed": "no_outcome", "busy": "no_answer", "no-answer": "no_answer"}.get(
            form.get("CallStatus", ""), "failed")
        ai.finish(call_id, outcome, duration=int(form.get("CallDuration") or 0))
        return Response(status_code=204)

    return app
