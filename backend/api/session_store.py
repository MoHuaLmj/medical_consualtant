from typing import Dict, List, Optional
from datetime import datetime


class Session:
    def __init__(self, session_id: str, age: int = None, gender: str = None, medical_history: list = None):
        self.session_id = session_id
        self.age = age
        self.gender = gender
        self.medical_history = medical_history or []
        self.messages: List[Dict[str, str]] = []
        self.created_at = datetime.now()

    def add_message(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})

    def to_dict(self):
        return {
            "session_id": self.session_id,
            "age": self.age,
            "gender": self.gender,
            "medical_history": self.medical_history,
            "messages": self.messages,
            "created_at": self.created_at.isoformat(),
        }


class SessionStore:
    def __init__(self, max_sessions: int = 1000):
        self._sessions: Dict[str, Session] = {}
        self.max_sessions = max_sessions

    def get_or_create(self, session_id: str, age: int = None, gender: str = None, medical_history: list = None) -> Session:
        if session_id in self._sessions:
            session = self._sessions[session_id]
            if age is not None:
                session.age = age
            if gender is not None:
                session.gender = gender
            if medical_history:
                session.medical_history = medical_history
            return session
        # Clean old sessions if too many
        if len(self._sessions) >= self.max_sessions:
            oldest = sorted(self._sessions.values(), key=lambda s: s.created_at)[:100]
            for s in oldest:
                del self._sessions[s.session_id]
        session = Session(session_id, age, gender, medical_history)
        self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> Optional[Session]:
        return self._sessions.get(session_id)


# Global session store instance
session_store = SessionStore()
