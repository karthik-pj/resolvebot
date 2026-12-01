"""
sessions.py - in-memory chat memory, keyed by session_id (PDF §2.5 "Memory").

A session belongs to the customer who started it. Another customer using the
same session_id gets HTTP 403 (handled in main.py).
Memory is lost on restart - acceptable for this assignment (see README).
"""
import threading
from dataclasses import dataclass, field


class SessionForbidden(Exception):
    pass


@dataclass
class Session:
    session_id: str
    customer_id: str
    history: list[dict] = field(default_factory=list)   # [{"role": "user"/"assistant", "content": ...}]
    pending: dict | None = None                          # the ONE waiting proposal: {"name":..., "args":...}
    lock: threading.Lock = field(default_factory=threading.Lock)  # one message at a time per chat


class SessionStore:
    def __init__(self):
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def get_or_create(self, session_id: str, customer_id: str) -> Session:
        with self._lock:
            s = self._sessions.get(session_id)
            if s is None:
                s = Session(session_id, customer_id)
                self._sessions[session_id] = s
            elif s.customer_id != customer_id:
                raise SessionForbidden(session_id)
            return s
