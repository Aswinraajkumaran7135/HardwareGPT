"""Isolated, lock-serialized, bounded ephemeral session lifecycle manager."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from hardwaregpt.conversation.config import ConversationConfig
from hardwaregpt.conversation.context import evict_session_state_to_bounds
from hardwaregpt.conversation.models import (
    SessionContextView,
    SessionStateSnapshot,
)


@dataclass
class _ManagedSession:
    session_id: str
    state: SessionStateSnapshot
    lock: threading.RLock = field(default_factory=threading.RLock)
    last_activity_mono: float = field(default_factory=time.monotonic)
    active_requests: int = 0
    closed: bool = False


class SessionNotFoundError(KeyError):
    """Raised when session ID is missing, expired, or closed."""


class SessionCapacityError(RuntimeError):
    """Raised when max active sessions or global memory bounds cannot accept a new session."""


class ConversationSessionStore:
    """Thread-safe in-memory manager enforcing strict session isolation and bounds."""

    def __init__(self, config: ConversationConfig | None = None) -> None:
        self._config = config or ConversationConfig()
        self._store_lock = threading.Lock()
        self._sessions: dict[str, _ManagedSession] = {}

    @property
    def config(self) -> ConversationConfig:
        """Return immutable ConversationConfig."""
        return self._config

    def _serialized_bytes(self, state: SessionStateSnapshot) -> int:
        return len(state.model_dump_json().encode("utf-8"))

    def _total_bytes_unlocked(self) -> int:
        return sum(self._serialized_bytes(s.state) for s in self._sessions.values())

    def _purge_expired_unlocked(self, now_mono: float) -> int:
        expired_ids = [
            sid
            for sid, sess in self._sessions.items()
            if sess.active_requests == 0
            and (sess.closed or (now_mono - sess.last_activity_mono) >= self._config.session_ttl_seconds)
        ]
        for sid in expired_ids:
            self._sessions[sid].closed = True
            del self._sessions[sid]
        return len(expired_ids)

    def _evict_oldest_idle_unlocked(self) -> bool:
        idle = [
            (sid, sess)
            for sid, sess in self._sessions.items()
            if sess.active_requests == 0
        ]
        if not idle:
            return False
        victim_id, victim_sess = min(idle, key=lambda pair: pair[1].last_activity_mono)
        victim_sess.closed = True
        del self._sessions[victim_id]
        return True

    def create_session(self) -> str:
        """Allocate a new isolated ephemeral session, purging expired/idle sessions cleanly."""
        now_utc = datetime.now(timezone.utc)
        now_mono = time.monotonic()
        with self._store_lock:
            self._purge_expired_unlocked(now_mono)
            while len(self._sessions) >= self._config.max_active_sessions:
                if not self._evict_oldest_idle_unlocked():
                    raise SessionCapacityError(
                        f"Maximum active sessions ({self._config.max_active_sessions}) are currently in flight."
                    )
            while self._total_bytes_unlocked() >= self._config.max_total_memory_bytes:
                if not self._evict_oldest_idle_unlocked():
                    raise SessionCapacityError(
                        f"Total conversation memory budget ({self._config.max_total_memory_bytes} bytes) exhausted."
                    )

            sid = uuid.uuid4().hex
            init_state = SessionStateSnapshot(
                created_at_utc=now_utc,
                last_activity_utc=now_utc,
                session_epoch=0,
                turn_counter=0,
            )
            self._sessions[sid] = _ManagedSession(
                session_id=sid,
                state=init_state,
                last_activity_mono=now_mono,
            )
            return sid

    def _get_live_session(self, session_id: str) -> _ManagedSession:
        now_mono = time.monotonic()
        with self._store_lock:
            self._purge_expired_unlocked(now_mono)
            sess = self._sessions.get(session_id)
            if sess is None or sess.closed:
                raise SessionNotFoundError("Conversation session does not exist or has expired/closed.")
            if (now_mono - sess.last_activity_mono) >= self._config.session_ttl_seconds:
                if sess.active_requests == 0:
                    sess.closed = True
                    del self._sessions[session_id]
                raise SessionNotFoundError("Conversation session expired due to inactivity.")
            return sess

    def active_session_count(self) -> int:
        """Purge expired idle sessions and return active session count."""
        with self._store_lock:
            self._purge_expired_unlocked(time.monotonic())
            return len(self._sessions)

    def total_serialized_bytes(self) -> int:
        """Return total UTF-8 serialized JSON bytes across retained sessions."""
        with self._store_lock:
            self._purge_expired_unlocked(time.monotonic())
            return self._total_bytes_unlocked()

    def begin_turn_reservation(
        self,
        session_id: str,
        *,
        acquire_timeout_s: float | None = None,
    ) -> tuple[_ManagedSession, SessionStateSnapshot, int]:
        """Acquire per-session lock & increment active_requests atomically.

        Serializes concurrent turns against the same session without holding `_store_lock`
        during LLM orchestration, while allowing `reset_session()` / `close_session()` via
        epoch invalidation.
        """
        sess = self._get_live_session(session_id)
        timeout = (
            min(self._config.session_lock_timeout_s, max(0.05, acquire_timeout_s))
            if acquire_timeout_s is not None
            else self._config.session_lock_timeout_s
        )
        if not sess.lock.acquire(timeout=timeout):
            raise TimeoutError("Another request is currently active for this conversation session.")
        if sess.closed:
            sess.lock.release()
            raise SessionNotFoundError("Conversation session closed.")
        with self._store_lock:
            sess.active_requests += 1
        # Keep sess.lock held ONLY until caller calls release_turn_reservation OR holds per-session serialization!
        return sess, sess.state, sess.state.session_epoch

    def commit_turn_state(
        self,
        sess: _ManagedSession,
        *,
        expected_epoch: int,
        new_state: SessionStateSnapshot,
        deadline_mono: float,
    ) -> bool:
        """Commit updated state only if epoch matches, session live/unexpired, and deadline valid."""
        now_mono = time.monotonic()
        if now_mono >= deadline_mono:
            return False
        if sess.closed:
            return False
        if sess.state.session_epoch != expected_epoch:
            return False
        if (now_mono - sess.last_activity_mono) >= self._config.session_ttl_seconds and sess.state.turn_counter > 0:
            return False

        bounded = evict_session_state_to_bounds(new_state, config=self._config)
        # Check global memory budget before storing
        with self._store_lock:
            if sess.closed or sess.session_id not in self._sessions:
                return False
            sess.state = bounded
            sess.last_activity_mono = now_mono
            while self._total_bytes_unlocked() > self._config.max_total_memory_bytes:
                if not self._evict_oldest_idle_unlocked():
                    break
        return True

    def end_turn_reservation(self, sess: _ManagedSession) -> None:
        with self._store_lock:
            sess.active_requests = max(0, sess.active_requests - 1)
        sess.lock.release()

    def reset_session(self, session_id: str) -> None:
        """Clear session history/topics immediately and increment epoch to abort stale commits.

        Note: Never blocks behind slow orchestration because it bumps epoch atomically on state.
        """
        with self._store_lock:
            sess = self._sessions.get(session_id)
            if sess is None or sess.closed:
                raise SessionNotFoundError("Conversation session does not exist or is closed.")
            now_utc = datetime.now(timezone.utc)
            now_mono = time.monotonic()
            next_epoch = sess.state.session_epoch + 1
            sess.state = SessionStateSnapshot(
                created_at_utc=sess.state.created_at_utc,
                last_activity_utc=now_utc,
                session_epoch=next_epoch,
                turn_counter=0,
            )
            sess.last_activity_mono = now_mono

    def close_session(self, session_id: str) -> None:
        """Permanently close session, bump epoch, clear references, and prevent resurrection."""
        with self._store_lock:
            sess = self._sessions.pop(session_id, None)
            if sess is None:
                return
            sess.closed = True
            sess.state = SessionStateSnapshot(
                created_at_utc=sess.state.created_at_utc,
                last_activity_utc=datetime.now(timezone.utc),
                session_epoch=sess.state.session_epoch + 1,
                turn_counter=0,
            )

    def get_sanitized_context_view(self, session_id: str) -> SessionContextView:
        """Return `/context` summary without session ID, raw prompts, or private paths."""
        sess = self._get_live_session(session_id)
        with self._store_lock:
            st = sess.state
            hist_desc = tuple(
                f"{comp}: {rec.availability_status} (turn {rec.turn_index}, {rec.observed_at_utc.strftime('%H:%M:%SZ')}, scope={rec.scope}, {rec.freshness})"
                for comp, rec in sorted(st.historical_by_component.items())
            )
            return SessionContextView(
                turn_count=st.turn_counter,
                retained_turns=len(st.turns),
                active_topic=st.active_topic,
                recent_topics=st.recent_topics,
                last_answer_status=st.last_answer_status,
                pending_clarification_candidates=(
                    st.pending_clarification.candidates if st.pending_clarification else ()
                ),
                retained_historical_summary=hist_desc,
                session_serialized_bytes=self._serialized_bytes(st),
            )
