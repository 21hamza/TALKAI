"""SQLite storage. One short-lived connection per operation keeps it thread-safe."""
import sqlite3
import time
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS leads (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  company TEXT NOT NULL DEFAULT '',
  title TEXT NOT NULL DEFAULT '',
  phone TEXT NOT NULL UNIQUE,
  email TEXT NOT NULL DEFAULT '',
  notes TEXT NOT NULL DEFAULT '',
  consent INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'new',
  score INTEGER,
  next_step TEXT NOT NULL DEFAULT '',
  attempts INTEGER NOT NULL DEFAULT 0,
  next_attempt_at REAL NOT NULL DEFAULT 0,
  crm_id TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS calls (
  id INTEGER PRIMARY KEY,
  lead_id INTEGER NOT NULL REFERENCES leads(id),
  channel TEXT NOT NULL,                  -- demo | phone
  status TEXT NOT NULL DEFAULT 'active',  -- active | ended
  outcome TEXT NOT NULL DEFAULT '',
  meeting_time TEXT NOT NULL DEFAULT '',
  summary TEXT NOT NULL DEFAULT '',
  twilio_sid TEXT NOT NULL DEFAULT '',
  duration INTEGER,
  started_at REAL NOT NULL,
  ended_at REAL
);
-- Only one live call per lead, enforced by the database.
CREATE UNIQUE INDEX IF NOT EXISTS one_active_call ON calls(lead_id) WHERE status = 'active';
CREATE TABLE IF NOT EXISTS turns (
  call_id INTEGER NOT NULL REFERENCES calls(id),
  n INTEGER NOT NULL,
  role TEXT NOT NULL,                     -- agent | prospect
  text TEXT NOT NULL,
  source TEXT NOT NULL DEFAULT '',        -- script | claude | rules
  ends_call INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL,
  UNIQUE (call_id, n, role)
);
CREATE TABLE IF NOT EXISTS tasks (
  id INTEGER PRIMARY KEY,
  call_id INTEGER NOT NULL REFERENCES calls(id),
  kind TEXT NOT NULL,                     -- summarize | sms | email | crm
  status TEXT NOT NULL DEFAULT 'pending', -- pending | running | done | skipped | failed
  attempts INTEGER NOT NULL DEFAULT 0,
  run_at REAL NOT NULL DEFAULT 0,
  detail TEXT NOT NULL DEFAULT '',
  UNIQUE (call_id, kind)
);
"""


class Database:
    def __init__(self, path: str):
        self.path = path
        with self.connect() as c:
            c.execute("PRAGMA journal_mode = WAL")
            c.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:  # commit on success, roll back on error
                yield conn
        finally:
            conn.close()

    def all(self, sql: str, *args) -> list[dict]:
        with self.connect() as c:
            return [dict(r) for r in c.execute(sql, args)]

    def one(self, sql: str, *args) -> dict | None:
        rows = self.all(sql, *args)
        return rows[0] if rows else None

    def run(self, sql: str, *args) -> int:
        """Run a write and return the number of rows it changed."""
        with self.connect() as c:
            return c.execute(sql, args).rowcount

    def insert(self, sql: str, *args) -> int:
        with self.connect() as c:
            return c.execute(sql, args).lastrowid


def now() -> float:
    return time.time()
