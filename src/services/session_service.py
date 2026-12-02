"""Process-local session manager for landmark-based NARS analysis.

This first API implementation deliberately receives MediaPipe landmarks,
not camera frames. Camera access and pose inference remain on the client.
Session analyzer state is process-local; use one API worker for this
prototype. A shared state store is required before multi-worker deployment.
"""

import os
from threading import RLock
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

from src.database import db
from src.database.repositories import (
    session_repository,
    live_session_repository,
    patient_repository,
    assessment_repository,
)
from src.exercises.analyzer import ExerciseAnalyzer
from src.exercises.catalogue import get_exercise_config
from src.services.patient_service import get_patient


class SessionNotFoundError(LookupError):
    pass


class SessionConflictError(RuntimeError):
    pass


class SessionValidationError(ValueError):
    pass


class _SessionState:
    def __init__(self, session_id, patient_id, prescription, config, analyzer):
        self.session_id = session_id
        self.patient_id = patient_id
        self.prescription = prescription
        self.config = config
        self.analyzer = analyzer
        # Each analyzer has independent mutable state. Serialize only frames and
        # lifecycle operations for this session, never for every active patient.
        self.lock = RLock()
        self.last_timestamp = None
        self.frame_count = 0
        self.last_activity_monotonic = monotonic()


class SessionManager:
    """Owns analyzer instances and serializes updates per session."""

    def __init__(self, max_active_sessions=None):
        self._sessions = {}
        self._starting_sessions = 0
        self._lock = RLock()
        configured_limit = max_active_sessions or int(
            os.getenv("NARS_MAX_ACTIVE_SESSIONS", "4")
        )
        if configured_limit < 1:
            raise ValueError("NARS_MAX_ACTIVE_SESSIONS must be at least 1.")
        self.max_active_sessions = configured_limit
        self.idle_timeout_seconds = float(
            os.getenv("NARS_SESSION_IDLE_TIMEOUT_SECONDS", "900")
        )
        if self.idle_timeout_seconds <= 0:
            raise ValueError("NARS_SESSION_IDLE_TIMEOUT_SECONDS must be positive.")

    def cleanup_idle_sessions(self, database_session=None):
        """Expire abandoned in-process analyzers and persist their terminal state."""
        now = monotonic()
        with self._lock:
            candidates = list(self._sessions.items())

        expired_count = 0
        for session_id, state in candidates:
            # Do not hold the manager lock while waiting for an in-flight frame.
            # Keep the analyzer registered until its durable terminal state commits;
            # a database failure must not leave an ACTIVE row without live state.
            with state.lock:
                if now - state.last_activity_monotonic < self.idle_timeout_seconds:
                    continue
                with self._lock:
                    if self._sessions.get(session_id) is not state:
                        continue
                if database_session is not None:
                    live_session_repository.finish_live_session(
                        database_session, session_id, "INTERRUPTED",
                        frames_received=state.frame_count,
                    )
                with self._lock:
                    if self._sessions.get(session_id) is state:
                        del self._sessions[session_id]
                        expired_count += 1
        return expired_count

    def start(self, patient_id, database_session=None):
        # Expire abandoned sessions before evaluating capacity.
        self.cleanup_idle_sessions(database_session)
        # Reserve capacity before doing patient/prescription database work so
        # concurrent requests cannot exceed the configured in-process limit.
        with self._lock:
            if len(self._sessions) + self._starting_sessions >= self.max_active_sessions:
                raise SessionConflictError(
                    "The API has reached its active rehabilitation session limit."
                )
            self._starting_sessions += 1
        try:
            return self._start_reserved(patient_id, database_session)
        finally:
            with self._lock:
                self._starting_sessions -= 1

    def _start_reserved(self, patient_id, database_session=None):
        if database_session is None:
            get_patient(patient_id)
            prescription = db.get_active_prescription(patient_id)
            areas = None
        else:
            get_patient(patient_id, session=database_session)
            approved = assessment_repository.list_recommendations(
                database_session, patient_id, status="APPROVED"
            )
            prescription = approved[0] if approved else None
            areas = patient_repository.list_affected_areas(
                database_session, patient_id
            )
        if prescription is None:
            raise SessionValidationError(
                "The patient does not have an active therapist-approved prescription."
            )

        config = get_exercise_config(
            prescription.get("exercise_id") or prescription.get("exercise")
        )
        if config is None or not config.implemented:
            raise SessionValidationError(
                "The prescribed exercise is not currently implemented."
            )

        side = (prescription.get("affected_side") or "").upper()
        if not side:
            if database_session is None:
                legacy_areas = db.get_affected_areas(patient_id)
                side = legacy_areas[0][1].upper() if legacy_areas else ""
            else:
                side = areas[0].side.upper() if areas else ""
        if side not in config.sides:
            raise SessionValidationError(
                "The active prescription has no supported affected side."
            )

        parameters = prescription.get("parameters") or None
        analyzer = ExerciseAnalyzer(config, side, parameters)
        session_id = str(uuid4())
        state = _SessionState(
            session_id, patient_id, prescription, config, analyzer
        )
        if database_session is not None:
            live_session_repository.create_live_session(
                database_session,
                session_id=session_id,
                patient_id=patient_id,
                prescription_id=prescription["recommendation_id"],
                exercise_id=config.exercise_id,
                affected_side=side,
            )
        with self._lock:
            self._sessions[session_id] = state
        return {
            "session_id": session_id,
            "patient_id": patient_id,
            "exercise_id": config.exercise_id,
            "exercise": config.display_name,
            "affected_side": side,
            "prescription_id": prescription["recommendation_id"],
            "status": "ACTIVE",
        }

    @staticmethod
    def _pose_results(frame):
        if frame.pose_landmarks is None:
            return None
        pose = SimpleNamespace(
            landmark=[SimpleNamespace(**point.model_dump())
                      for point in frame.pose_landmarks]
        )
        world = None
        if frame.pose_world_landmarks is not None:
            world = SimpleNamespace(
                landmark=[SimpleNamespace(**point.model_dump())
                          for point in frame.pose_world_landmarks]
            )
        return SimpleNamespace(
            pose_landmarks=pose,
            pose_world_landmarks=world,
        )

    def has_session(self, session_id):
        """Return whether an in-memory analyzer is active for this session."""
        with self._lock:
            state = self._sessions.get(session_id)
        if state is None:
            return False
        with state.lock:
            with self._lock:
                return (
                    self._sessions.get(session_id) is state
                    and monotonic() - state.last_activity_monotonic < self.idle_timeout_seconds
                )

    def add_frame(self, session_id, frame, database_session=None):
        with self._lock:
            state = self._sessions.get(session_id)
        if state is None:
            raise SessionNotFoundError("Active session was not found.")

        # Inference and analyzer mutation are protected per session. Other
        # patients can continue processing frames concurrently.
        with state.lock:
            with self._lock:
                if self._sessions.get(session_id) is not state:
                    raise SessionNotFoundError("Active session was not found.")
            if monotonic() - state.last_activity_monotonic >= self.idle_timeout_seconds:
                # Persist the terminal state before discarding the analyzer. If
                # persistence fails, retain the in-memory state for recovery.
                if database_session is not None:
                    live_session_repository.finish_live_session(
                        database_session, session_id, "INTERRUPTED",
                        frames_received=state.frame_count,
                    )
                with self._lock:
                    if self._sessions.get(session_id) is state:
                        del self._sessions[session_id]
                raise SessionNotFoundError("Session expired after inactivity.")
            if (
                state.last_timestamp is not None
                and frame.timestamp_s <= state.last_timestamp
            ):
                raise SessionValidationError(
                    "Frame timestamps must increase strictly within a session."
                )

            if frame.image_width and frame.image_height:
                state.analyzer.set_image_size(frame.image_width, frame.image_height)

            results = self._pose_results(frame)
            analysis = state.analyzer.update(
                results, timestamp=frame.timestamp_s
            )
            state.last_timestamp = frame.timestamp_s
            state.frame_count += 1
            state.last_activity_monotonic = monotonic()
            return {
                "status": analysis.status,
                "angle": analysis.angle,
                "plane": analysis.plane,
                "reps": analysis.reps,
                "movement_active": analysis.movement_active,
            }

    def complete(self, session_id, database_session=None):
        with self._lock:
            state = self._sessions.get(session_id)
        if state is None:
            raise SessionNotFoundError("Active session was not found.")

        with state.lock:
            with self._lock:
                if self._sessions.get(session_id) is not state:
                    raise SessionNotFoundError("Active session was not found.")
            if state.frame_count == 0:
                raise SessionValidationError(
                    "A session with no received frames cannot be saved."
                )

            if monotonic() - state.last_activity_monotonic >= self.idle_timeout_seconds:
                # Keep the analyzer until the durable interruption commits.
                if database_session is not None:
                    live_session_repository.finish_live_session(
                        database_session, session_id, "INTERRUPTED",
                        frames_received=state.frame_count,
                    )
                with self._lock:
                    if self._sessions.get(session_id) is state:
                        del self._sessions[session_id]
                raise SessionNotFoundError("Session expired after inactivity.")

            summary = state.analyzer.summary()
            summary["session_status"] = db.SESSION_STATUS_COMPLETE
            if database_session is None:
                session_db_id = db.save_session_summary(
                    patient_id=state.patient_id,
                    exercise_name=state.config.display_name,
                    stats=summary,
                    prescription_id=state.prescription["recommendation_id"],
                    session_status=db.SESSION_STATUS_COMPLETE,
                )
            else:
                try:
                    session_db_id = session_repository.save_session_summary(
                        database_session,
                        patient_id=state.patient_id,
                        exercise_name=state.config.display_name,
                        stats=summary,
                        prescription_id=state.prescription["recommendation_id"],
                        session_status=db.SESSION_STATUS_COMPLETE,
                        commit=False,
                    )
                    live_session_updated = live_session_repository.finish_live_session(
                        database_session, session_id, "COMPLETED",
                        frames_received=state.frame_count,
                        commit=False,
                    )
                    if not live_session_updated:
                        raise SessionConflictError(
                            "The live session is no longer active."
                        )
                    database_session.commit()
                except Exception:
                    database_session.rollback()
                    raise
            with self._lock:
                if self._sessions.get(session_id) is state:
                    del self._sessions[session_id]

            return {
                "session_id": session_db_id,
                "patient_id": state.patient_id,
                "exercise_id": state.config.exercise_id,
                "exercise": state.config.display_name,
                "status": db.SESSION_STATUS_COMPLETE,
                "summary": summary,
            }

    def cancel(self, session_id, database_session=None):
        with self._lock:
            state = self._sessions.get(session_id)
        if state is None:
            raise SessionNotFoundError("Active session was not found.")

        with state.lock:
            with self._lock:
                if self._sessions.get(session_id) is not state:
                    raise SessionNotFoundError("Active session was not found.")
            if database_session is not None:
                live_session_repository.finish_live_session(
                    database_session, session_id, "CANCELLED",
                    frames_received=state.frame_count,
                )
            with self._lock:
                if self._sessions.get(session_id) is state:
                    del self._sessions[session_id]
            return {"session_id": session_id, "status": "CANCELLED"}


session_manager = SessionManager()
