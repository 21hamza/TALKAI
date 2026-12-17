"""Everything that talks to an outside service: Twilio, HubSpot and email."""
import smtplib
import ssl
from email.message import EmailMessage

import httpx
from twilio.http.http_client import TwilioHttpClient
from twilio.request_validator import RequestValidator
from twilio.rest import Client
from twilio.twiml.voice_response import Connect, Gather, VoiceResponse

from .config import Settings


class Phone:
    def __init__(self, s: Settings):
        self.s = s
        self.client = None
        if s.phone_enabled:
            self.client = Client(s.twilio_sid, s.twilio_token, http_client=TwilioHttpClient(timeout=15))

    def place_call(self, to: str, call_id: int) -> str:
        base = self.s.public_base_url
        call = self.client.calls.create(
            to=to, from_=self.s.twilio_number, timeout=25, time_limit=600,
            url=f"{base}/twilio/answer?call_id={call_id}",
            status_callback=f"{base}/twilio/status?call_id={call_id}",
            status_callback_event=["completed"],
        )
        return call.sid

    def send_sms(self, to: str, body: str) -> str:
        return self.client.messages.create(to=to, from_=self.s.twilio_number, body=body).sid

    def is_from_twilio(self, url: str, form: dict, signature: str) -> bool:
        return RequestValidator(self.s.twilio_token).validate(url, form, signature)

    def say_and_listen(self, text: str, call_id: int, n: int) -> str:
        """TwiML: speak, then send whatever the prospect says to /twilio/turn."""
        r = VoiceResponse()
        g = Gather(input="speech", method="POST", timeout=6, speech_timeout="auto",
                   action=f"/twilio/turn?call_id={call_id}&n={n}",
                   action_on_empty_result=True, language=self.s.speech_language)
        g.say(text, voice=self.s.voice)
        r.append(g)
        return str(r)

    def say_and_hang_up(self, text: str) -> str:
        r = VoiceResponse()
        r.say(text, voice=self.s.voice)
        r.hangup()
        return str(r)

    @staticmethod
    def hang_up() -> str:
        r = VoiceResponse()
        r.hangup()
        return str(r)

    def live(self, call_id: int, token: str) -> str:
        """TwiML: hand the call to Conversation Relay, which talks to live.py over a WebSocket."""
        r = VoiceResponse()
        connect = Connect(action=f"/twilio/live-ended?call_id={call_id}", method="POST")
        connect.conversation_relay(
            url=f"{self.s.public_base_url.replace('https://', 'wss://', 1)}/live/{call_id}/{token}",
            language=self.s.speech_language, tts_provider=self.s.live_voice_provider, voice=self.s.live_voice,
            interruptible="speech",           # stop talking when the prospect starts
            interrupt_sensitivity="medium",   # but not for every small noise
            ignoreBackchannel="true",         # or for "uh-huh"
            echo_prompt_filtering="true",     # or for the agent's own voice
            turn_detection="true",            # judge from meaning whether they have finished
            hints=f"{self.s.campaign['company']},{self.s.campaign['agent_name']}")
        r.append(connect)
        return str(r)

    @staticmethod
    def wait_for(call_id: int, n: int) -> str:
        r = VoiceResponse()
        r.pause(length=2)
        r.redirect(f"/twilio/turn?call_id={call_id}&n={n}", method="POST")
        return str(r)


class HubSpot:
    BASE = "https://api.hubapi.com/crm/v3/objects"

    def __init__(self, token: str, transport: httpx.BaseTransport | None = None):
        self.http = httpx.Client(headers={"Authorization": f"Bearer {token}"}, timeout=15, transport=transport)

    def _post(self, path: str, body: dict, method: str = "POST") -> dict:
        r = self.http.request(method, self.BASE + path, json=body)
        r.raise_for_status()
        return r.json()

    def upsert_contact(self, lead: dict) -> str:
        """Find the contact by email, then phone. Update it if it exists, create it if not."""
        first, _, last = lead["name"].partition(" ")
        props = {"firstname": first, "lastname": last, "company": lead["company"],
                 "jobtitle": lead["title"], "phone": lead["phone"], "email": lead["email"]}
        props = {k: v for k, v in props.items() if v}  # never blank out CRM data
        contact_id = lead["crm_id"]
        for key in ("email", "phone"):
            if contact_id or not lead[key]:
                continue
            found = self._post("/contacts/search", {"limit": 1, "filterGroups": [
                {"filters": [{"propertyName": key, "operator": "EQ", "value": lead[key]}]}]})
            if found["results"]:
                contact_id = found["results"][0]["id"]
        if contact_id:
            self._post(f"/contacts/{contact_id}", {"properties": props}, "PATCH")
            return contact_id
        return self._post("/contacts", {"properties": props})["id"]

    def add_note(self, contact_id: str, text: str, timestamp_ms: int) -> str:
        return self._post("/notes", {
            "properties": {"hs_note_body": text, "hs_timestamp": timestamp_ms},
            "associations": [{"to": {"id": contact_id}, "types": [
                {"associationCategory": "HUBSPOT_DEFINED", "associationTypeId": 202}]}],
        })["id"]


def send_email(s: Settings, to: str, subject: str, body: str) -> None:
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = s.smtp_from, to, subject
    msg.set_content(body)
    with smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=15) as server:
        server.starttls(context=ssl.create_default_context())
        if s.smtp_user:
            server.login(s.smtp_user, s.smtp_password)
        server.send_message(msg)
