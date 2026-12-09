"""RepairMate (offline): household appliance troubleshooting chatbot. FastAPI + SQLite, no API key and no external AI service.

Run:  python -m uvicorn app:app --reload --port 8000
"""
import pathlib
import re
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import engine

BASE = pathlib.Path(__file__).parent
DB_PATH = BASE / "chat.db"
MAX_INPUT_CHARS = 500

app = FastAPI(title="RepairMate: Household Appliance Troubleshooting Assistant (offline)")

# ---------------------------------------------------------------- privacy
_REDACTIONS = [
    (re.compile(r"(?:\+91[\s-]?|0)?\b[6-9]\d{4}[\s-]?\d{5}\b"), "[PHONE REMOVED]"),
    (re.compile(r"\b(?:\d[ -]?){12,19}\b"), "[NUMBER REMOVED]"),
    (re.compile(r"\b[\w.\-]{2,}@[a-zA-Z]{2,}\b"), "[ID REMOVED]"),
]


def redact(text: str):
    out, secret = text, False
    for pattern, repl in _REDACTIONS:
        new = pattern.sub(repl, out)
        if new != out and repl in ("[PHONE REMOVED]", "[NUMBER REMOVED]", "[ID REMOVED]"):
            secret = True
        out = new
    return out, out != text, secret


# ---------------------------------------------------------------- database
SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
  session_id TEXT PRIMARY KEY, created_at TEXT, cleared_before INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS messages(
  message_id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT,
  latency_ms INTEGER, tokens_used INTEGER, created_at TEXT);
CREATE TABLE IF NOT EXISTS feedback(
  feedback_id INTEGER PRIMARY KEY AUTOINCREMENT, message_id INTEGER, rating INTEGER, created_at TEXT);
CREATE TABLE IF NOT EXISTS test_results(
  test_id INTEGER PRIMARY KEY AUTOINCREMENT, query TEXT, expected TEXT, actual TEXT,
  correct INTEGER, latency_ms INTEGER);
"""


def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


with closing(db()) as _con, _con:
    _con.executescript(SCHEMA)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_SID = re.compile(r"^[A-Za-z0-9\-]{8,64}$")


def check_sid(sid: str) -> str:
    if not _SID.match(sid or ""):
        raise HTTPException(400, "Invalid session id.")
    return sid


# per-session scratch state (which answers were already shown, for "tell me more")
SESSION_STATE: dict = {}


# ---------------------------------------------------------------- API
class ChatIn(BaseModel):
    session_id: str
    message: str


class FeedbackIn(BaseModel):
    message_id: int
    rating: int  # +1 or -1


@app.post("/api/chat")
def chat(body: ChatIn):
    sid = check_sid(body.session_id)
    text = body.message.strip()
    if not text:
        raise HTTPException(400, "Please type a message before sending.")
    if len(text) > MAX_INPUT_CHARS:
        raise HTTPException(400, f"Message too long. Please keep it under {MAX_INPUT_CHARS} characters.")

    clean, redacted, secret = redact(text)

    with closing(db()) as con, con:
        con.execute("INSERT OR IGNORE INTO sessions(session_id, created_at) VALUES(?,?)", (sid, now()))
        cleared = con.execute("SELECT cleared_before FROM sessions WHERE session_id=?", (sid,)).fetchone()[0]
        row = con.execute(
            "SELECT content FROM messages WHERE session_id=? AND role='user' AND message_id>? "
            "ORDER BY message_id DESC LIMIT 1", (sid, cleared)).fetchone()
        prev_user = row["content"] if row else ""
        con.execute("INSERT INTO messages(session_id, role, content, created_at) VALUES(?,?,?,?)",
                    (sid, "user", clean, now()))

    state = SESSION_STATE.setdefault(sid, {"ranked": [], "shown": set()})
    start = time.perf_counter()
    try:
        reply = engine.respond(clean, secret, prev_user, state)
    except FileNotFoundError:
        raise HTTPException(500, "knowledge.md was not found next to app.py.")
    latency_ms = int((time.perf_counter() - start) * 1000)

    with closing(db()) as con, con:
        cur = con.execute(
            "INSERT INTO messages(session_id, role, content, latency_ms, tokens_used, created_at) VALUES(?,?,?,?,?,?)",
            (sid, "bot", reply, latency_ms, None, now()))
        message_id = cur.lastrowid
    return {"reply": reply, "latency_ms": latency_ms, "message_id": message_id, "redacted": redacted}


@app.get("/api/history/{session_id}")
def history(session_id: str):
    sid = check_sid(session_id)
    with closing(db()) as con:
        row = con.execute("SELECT cleared_before FROM sessions WHERE session_id=?", (sid,)).fetchone()
        cleared = row[0] if row else 0
        rows = con.execute(
            "SELECT message_id, role, content, created_at FROM messages WHERE session_id=? AND message_id>? "
            "ORDER BY message_id", (sid, cleared)).fetchall()
    return {"messages": [dict(r) for r in rows]}


@app.post("/api/feedback")
def feedback(body: FeedbackIn):
    if body.rating not in (1, -1):
        raise HTTPException(400, "Rating must be +1 or -1.")
    with closing(db()) as con, con:
        if not con.execute("SELECT 1 FROM messages WHERE message_id=?", (body.message_id,)).fetchone():
            raise HTTPException(404, "Message not found.")
        con.execute("DELETE FROM feedback WHERE message_id=?", (body.message_id,))
        con.execute("INSERT INTO feedback(message_id, rating, created_at) VALUES(?,?,?)",
                    (body.message_id, body.rating, now()))
    return {"ok": True}


@app.post("/api/reset/{session_id}")
def reset(session_id: str):
    """Start a new conversation. Old messages stay in the log but the bot forgets them."""
    sid = check_sid(session_id)
    SESSION_STATE.pop(sid, None)
    with closing(db()) as con, con:
        con.execute("INSERT OR IGNORE INTO sessions(session_id, created_at) VALUES(?,?)", (sid, now()))
        con.execute("UPDATE sessions SET cleared_before=(SELECT COALESCE(MAX(message_id),0) FROM messages "
                    "WHERE session_id=?) WHERE session_id=?", (sid, sid))
    return {"ok": True}


@app.get("/api/health")
def health():
    try:
        n = len(engine.get_kb().chunks)
    except FileNotFoundError:
        n = 0
    return {"status": "ok", "mode": "offline (no API key)", "knowledge_chunks": n}


@app.get("/")
def index():
    return FileResponse(BASE / "index.html")
