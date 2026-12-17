# Sales AI

An AI agent that makes short sales calls. It phones a lead, holds a conversation, books a meeting or sends information, then scores the lead and updates the CRM.

You can try it in the browser without a phone or any accounts: you play the prospect.

## Try it in two minutes

You need Python 3.12 or newer.

```powershell
# Windows
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python run.py
```

```bash
# macOS or Linux
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python run.py
```

Open http://127.0.0.1:8000, choose **Import CSV**, pick `sample_leads.csv`, then **Start demo call**.

Without an API key, a simple rule-based agent answers. To use Claude, put your `ANTHROPIC_API_KEY` in `.env` and restart. Each reply is labelled "Claude" or "Backup rules", so you can see which one answered. **Talk hands-free** lets you speak instead of type, and you can interrupt the agent at any time.

**For the most natural demo voice, use Microsoft Edge.** The demo speaks with the voices your browser provides, and Edge includes voices marked "Natural". The best one is picked for you, and you can change it in the voice list during a call. Phone calls use a separate voice, set by `TWILIO_VOICE` in `.env`.

## How it works

```
Leads (CSV or form)
   |  clean phone numbers, merge duplicates
   v
Campaign picks the best leads  ->  consent, allowed number, calling hours, do-not-call
   v
Twilio places the call  <->  live.py  <->  Claude chooses the mood, action, tone and reply
   v                                            (backup rules if Claude fails)
Call ends
   v
Task queue: summary and score -> HubSpot, text with booking link, or email
            (retries with increasing waits)
```

| File | Job |
|---|---|
| `sales_ai/agent.py` | Prompt, Claude request, backup rules, call summary |
| `sales_ai/live.py` | Live conversation: when to talk, stop, wait and hang up |
| `sales_ai/service.py` | Leads, calling rules, conversation, task queue, worker |
| `sales_ai/integrations.py` | Twilio, HubSpot and email |
| `sales_ai/main.py` | Dashboard, API and Twilio webhooks |
| `sales_ai/db.py` | SQLite tables |
| `simulate.py` | Load test with simulated people |
| `campaign.toml` | What the agent sells and the only facts it may state |

## Design decisions

- **Claude returns JSON in a fixed schema.** The code acts on `action`, never on free text, and checks it. For example, a meeting without a time is not booked.
- **The decision comes before the words.** Claude writes its action first and its reply last, so the app can check the action before the first word is spoken.
- **Agreements survive a hang-up.** A booked meeting is saved the moment it is agreed, even if the person hangs up during the goodbye.
- **The AI introduction can't be interrupted**, so everyone hears that they are talking to an AI.
- **A call never goes silent.** Claude gets 6 to 8 seconds. If it fails, rules answer that turn.
- **Opt-outs don't depend on AI.** "Stop calling" is matched in code before Claude sees it, and that lead is blocked for good.
- **Repeated webhooks are harmless.** Turns are numbered and unique in the database, so a repeated request gets the stored reply.
- **Nobody is called or texted twice by accident.** The database allows one active call per lead, and a call's result is saved in the same step that ends it. Placing a call is never retried automatically. A text or email interrupted by a crash is flagged for a person.
- **Failures are visible.** CRM, email and summary tasks retry up to five times and respect rate limits. After that they show as failed, with a Retry button.

## Make a real phone call

1. Create a [Twilio](https://console.twilio.com) account and get a number that can make voice calls. A trial account can only call numbers you have verified. Calls to some countries must be enabled under Voice, Geo permissions.
2. Make the app reachable from the internet, for example `ngrok http 8000`.
3. In `.env`, set the three `TWILIO_` values, `PUBLIC_BASE_URL` (the https address from step 2), `ADMIN_PASSWORD`, and `ALLOWED_NUMBERS` with **your own number** in full, such as `+919876543210`.
4. Restart, add yourself as a lead, tick the consent box and choose **Call their phone**.

Nothing needs configuring in Twilio itself: the app sends the webhook address with each call. 
## Natural conversation on phone calls

Without this, phone calls take turns like a walkie-talkie. With it:

- **You can interrupt.** The agent stops, and Claude is told exactly which words you heard.
- **It waits for you to finish**, judging from meaning as well as silence. If you pause and carry on, it treats both parts as one thought.
- **"Uh-huh" doesn't stop it.**
- **It replies faster**, because Claude's words are spoken as they are written.
- **Its voice has emotion.** Claude picks a tone for each reply, such as calm or cheerful, to suit how you seem to feel.
- **It doesn't hang up on you.** If you speak during the goodbye, the conversation continues.

Browser demo calls always work this way. To switch it on for phone calls:

1. Get one normal call working first (see above).
2. In the Twilio Console, open the Voice settings and accept the **Predictive and Generative AI/ML Features Addendum**.
3. Set `LIVE_CONVERSATION=true` in `.env` and restart.

This uses Twilio Conversation Relay, which is charged per minute on top of the call. To change the voice, set `LIVE_VOICE` to an ElevenLabs voice ID followed by `-v4`. Other voices work, but only ElevenLabs v3 and v4 follow the tone directions. If live mode fails at the start of a call, the app tries to carry on in the simple mode.

## Run a campaign

Import your leads, then choose **Start campaign** on the dashboard. The app calls everyone who has consent, best score first, on several lines at once. The **Interested** tab shows only people who booked a meeting or asked for information, and **Download CSV** gives that list to a salesperson.

- `MAX_CONCURRENT_CALLS` sets how many calls run at once, and `CALLS_PER_SECOND` how fast new ones start. Twilio has its own limits on both, which depend on your account and its approved business profile.
- Pausing stops new calls. Calls in progress finish normally.
- After three failed calls in a row, the campaign pauses itself, for example when your Twilio balance runs out.

To see it under load without calling anyone:

```bash
python simulate.py 100
```

This runs 100 simulated live calls at once, including interruptions, through the real webhooks, WebSockets and database. Twilio, Claude and the people are stand-ins.


## Before calling anyone else

Many countries restrict automated and AI-voice calls, and often require prior consent, registration or do-not-call checks. In India, look at TRAI's commercial communication rules. In the US, look at the TCPA. Check what applies to you first. The app discloses that it is an AI, requires recorded consent and honours opt-outs, but that does not make a campaign legal by itself.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use stand-ins for Claude, Twilio and HubSpot, so they cost nothing and call nobody.

## Limits

- One server with SQLite. In simulations it handled 200 live calls at once without slowing down. Thousands would need PostgreSQL and several servers.
- Mood is judged from words only. The app never hears tone of voice, so it can miss sarcasm or a quiet sigh.
- In the browser demo, use headphones for hands-free talking. Without them the agent can hear itself.
- Meeting times are saved as spoken. They are not written to a calendar.
- Voicemail is not detected.
- Phone conversations are stored as text in `sales_ai.db`. Delete them when you no longer need them.

## Docker

```bash
docker build -t sales-ai .
docker run --env-file .env -p 127.0.0.1:8000:8000 -v sales-ai-data:/data sales-ai
```
