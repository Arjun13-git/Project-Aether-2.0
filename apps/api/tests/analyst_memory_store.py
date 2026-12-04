"""In-memory :class:`~aether.analyst.session.SessionStore` for Stage 5 tests (Stage 6 adds the PostGIS store).

It enforces the store contract the orchestrator relies on: canonical packet bytes checked against their hash
(D5), at most one non-failed session per (request_key, generation) (D6), an atomic queued → running claim,
attempts only while running, and a single terminal write.
"""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Mapping
from dataclasses import replace

from aether.analyst.packet import AnalystPacket
from aether.analyst.render import RenderedAssessment
from aether.analyst.session import TERMINAL, AnalystSession, AttemptRecord, RequestIdentity, SessionStatus


class StoreError(AssertionError):
    pass


class InMemorySessionStore:
    def __init__(self) -> None:
        self.sessions: dict[str, AnalystSession] = {}
        self._ids = itertools.count(1)

    def find_reusable(self, request_key: str, generation: int) -> AnalystSession | None:
        for s in self.sessions.values():
            if s.request_key == request_key and s.identity.generation == generation and s.status != "failed":
                return s
        return None

    def create(self, identity: RequestIdentity, packet: AnalystPacket) -> AnalystSession:
        if hashlib.sha256(packet.canonical_json).hexdigest() != packet.packet_sha256:
            raise StoreError("packet bytes do not match their hash")
        if self.find_reusable(identity.request_key, identity.generation) is not None:
            raise StoreError("a non-failed session already exists for this request key")
        sid = f"session-{next(self._ids)}"
        self.sessions[sid] = AnalystSession(sid, identity, packet)
        return self.sessions[sid]

    def get(self, session_id: str) -> AnalystSession:
        return self.sessions[session_id]

    def claim(self, session_id: str) -> bool:
        s = self.sessions[session_id]
        if s.status != "queued":
            return False
        s.status = "running"
        return True

    def add_attempt(self, session_id: str, record: AttemptRecord) -> None:
        s = self.sessions[session_id]
        if s.status != "running":
            raise StoreError("attempts can only be added to a running session")
        if len(s.attempts) >= 2 or record.attempt != len(s.attempts) + 1:
            raise StoreError("at most two attempts, in order")
        s.attempts.append(record)

    def finish(
        self,
        session_id: str,
        status: SessionStatus,
        *,
        error: Mapping[str, str] | None = None,
        answer_sha256: str | None = None,
        assessment: RenderedAssessment | None = None,
    ) -> None:
        s = self.sessions[session_id]
        if s.status in TERMINAL:
            raise StoreError("terminal sessions are immutable")
        if status not in TERMINAL:
            raise StoreError("finish needs a terminal status")
        if (status == "completed") != (assessment is not None):
            raise StoreError("an assessment exists exactly for completed sessions")
        s.status, s.error, s.answer_sha256, s.assessment = status, error, answer_sha256, assessment

    def tamper_packet(self, session_id: str, canonical_json: bytes) -> None:
        """Test hook: corrupt the stored packet bytes (D5 integrity check)."""
        s = self.sessions[session_id]
        s.packet = replace(s.packet, canonical_json=canonical_json)
