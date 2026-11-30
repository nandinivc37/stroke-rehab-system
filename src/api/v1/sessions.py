"""Landmark-streaming rehabilitation session endpoints."""

import asyncio
import json
import os
from time import monotonic

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, status
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from src.api.dependencies import get_db_session, get_current_user, assert_patient_access, require_session_access
from src.services.auth_service import AuthenticationError, decode_token
from src.schemas.session import (
    FrameAnalysisRead,
    PoseFrameCreate,
    SessionCompleteRead,
    SessionStart,
    SessionStarted,
)
from src.services import session_service
from src.services.patient_service import PatientNotFoundError

router = APIRouter(tags=["rehabilitation sessions"])
stream_router = APIRouter(tags=["rehabilitation streaming"])


def _process_frame_with_session(factory, session_id, frame):
    """Process one frame using a database session owned by this worker thread."""
    frame_session = factory()
    try:
        return session_service.session_manager.add_frame(
            session_id, frame, database_session=frame_session
        )
    finally:
        frame_session.close()


@router.post(
    "/sessions",
    response_model=SessionStarted,
    status_code=status.HTTP_201_CREATED,
)
def start_session(
    payload: SessionStart,
    database_session: Session = Depends(get_db_session),
    user=Depends(get_current_user),
):
    assert_patient_access(database_session, payload.patient_id, user)
    try:
        return session_service.session_manager.start(
            payload.patient_id, database_session=database_session
        )
    except PatientNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except session_service.SessionValidationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except session_service.SessionConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post(
    "/sessions/{session_id}/frames",
    response_model=FrameAnalysisRead,
)
def submit_pose_frame(
    session_id: str, payload: PoseFrameCreate,
    database_session: Session = Depends(get_db_session),
    _access=Depends(require_session_access),
):
    try:
        return session_service.session_manager.add_frame(
            session_id, payload, database_session=database_session
        )
    except session_service.SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except session_service.SessionValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/sessions/{session_id}/complete",
    response_model=SessionCompleteRead,
)
def complete_session(
    session_id: str,
    database_session: Session = Depends(get_db_session),
    _access=Depends(require_session_access),
):
    try:
        return session_service.session_manager.complete(session_id, database_session)
    except session_service.SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except session_service.SessionValidationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except session_service.SessionConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.delete("/sessions/{session_id}", status_code=status.HTTP_200_OK)
def cancel_session(
    session_id: str, database_session: Session = Depends(get_db_session),
    _access=Depends(require_session_access),
):
    try:
        return session_service.session_manager.cancel(
            session_id, database_session=database_session
        )
    except session_service.SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc



@stream_router.websocket("/sessions/{session_id}/stream")
async def stream_pose_frames(websocket: WebSocket, session_id: str):
    """Authenticated bidirectional stream of client-computed pose landmarks.

    The client sends an initial {"type": "authenticate", "access_token": "..."}
    message, then {"type": "frame", "frame": {...}} messages. Raw camera
    frames are intentionally not accepted by this endpoint.
    """
    await websocket.accept()
    factory = getattr(websocket.app.state, "database_session_factory", None)
    if factory is None:
        await websocket.close(code=1011, reason="Database is unavailable.")
        return

    try:
        try:
            max_message_bytes = int(os.getenv("NARS_WS_MAX_MESSAGE_BYTES", "65536"))
        except ValueError:
            max_message_bytes = 65536
        if max_message_bytes < 1:
            max_message_bytes = 65536

        auth_text = await asyncio.wait_for(websocket.receive_text(), timeout=10)
        if len(auth_text.encode("utf-8")) > max_message_bytes:
            await websocket.close(code=1009, reason="Message exceeds size limit.")
            return
        try:
            auth_message = json.loads(auth_text)
        except json.JSONDecodeError:
            await websocket.close(code=4401, reason="Authentication required.")
            return
        if not isinstance(auth_message, dict) or auth_message.get("type") != "authenticate":
            await websocket.close(code=4401, reason="Authentication required.")
            return

        session = factory()
        try:
            user = decode_token(session, str(auth_message.get("access_token", "")))
        except AuthenticationError:
            await websocket.close(code=4401, reason="Invalid or expired token.")
            return
        finally:
            session.close()

        if user.get("role") not in {"therapist", "admin"}:
            await websocket.close(code=4403, reason="Insufficient permissions.")
            return

        lifecycle_session = factory()
        try:
            session_service.session_manager.cleanup_idle_sessions(lifecycle_session)
            from src.database.repositories import live_session_repository
            durable = live_session_repository.get_live_session(
                lifecycle_session, session_id
            )
            is_active = durable is not None and durable.status == "ACTIVE"
            if is_active and user.get("role") != "admin":
                from src.database.repositories import assignment_repository
                is_active = assignment_repository.therapist_has_patient(
                    lifecycle_session,
                    patient_id=durable.patient_id,
                    therapist_user_id=user["user_id"],
                )
        finally:
            lifecycle_session.close()

        if not is_active or not session_service.session_manager.has_session(session_id):
            await websocket.close(code=4404, reason="Active session not found.")
            return

        await websocket.send_json({"type": "authenticated", "user_id": user["user_id"]})

        max_frames_per_second = int(os.getenv("NARS_WS_MAX_FRAMES_PER_SECOND", "30"))
        if max_frames_per_second < 1:
            max_frames_per_second = 30
        rate_window_started = monotonic()
        frames_in_window = 0

        while True:
            message_text = await websocket.receive_text()
            if len(message_text.encode("utf-8")) > max_message_bytes:
                await websocket.send_json({
                    "type": "error",
                    "code": "message_too_large",
                    "detail": "WebSocket message exceeds the configured size limit.",
                })
                await websocket.close(code=1009, reason="Message exceeds size limit.")
                return
            try:
                message = json.loads(message_text)
            except json.JSONDecodeError:
                await websocket.send_json({
                    "type": "error",
                    "code": "invalid_message",
                    "detail": "Message must contain valid JSON.",
                })
                continue
            if not isinstance(message, dict) or message.get("type") != "frame":
                await websocket.send_json({
                    "type": "error",
                    "code": "invalid_message",
                    "detail": "Expected a frame message.",
                })
                continue

            now = monotonic()
            if now - rate_window_started >= 1.0:
                rate_window_started = now
                frames_in_window = 0
            frames_in_window += 1
            if frames_in_window > max_frames_per_second:
                await websocket.send_json({
                    "type": "error",
                    "code": "rate_limit_exceeded",
                    "detail": "Frame rate limit exceeded for this connection.",
                })
                await websocket.close(code=4429, reason="Frame rate limit exceeded.")
                return

            try:
                frame = PoseFrameCreate.model_validate(message.get("frame", {}))
                analysis = await run_in_threadpool(
                    _process_frame_with_session,
                    factory,
                    session_id,
                    frame,
                )
            except ValidationError as exc:
                await websocket.send_json({
                    "type": "error",
                    "code": "invalid_frame",
                    "detail": exc.errors(include_url=False),
                })
                continue
            except session_service.SessionValidationError as exc:
                await websocket.send_json({
                    "type": "error",
                    "code": "invalid_frame_sequence",
                    "detail": str(exc),
                })
                continue
            except session_service.SessionNotFoundError:
                await websocket.close(code=4404, reason="Active session not found.")
                return

            await websocket.send_json({"type": "analysis", "data": analysis})
    except asyncio.TimeoutError:
        await websocket.close(code=4401, reason="Authentication timed out.")
    except WebSocketDisconnect:
        return
