"""WebSocket authentication and lifecycle tests for pose streaming."""

import asyncio
import threading

import pytest
from fastapi import WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from src.api.v1 import sessions as sessions_api
from src.services import auth_service



def test_frame_database_session_stays_in_worker_thread(monkeypatch):
    main_thread = threading.get_ident()
    thread_ids = {}

    class FakeSession:
        def __init__(self):
            thread_ids["created"] = threading.get_ident()

        def close(self):
            thread_ids["closed"] = threading.get_ident()

    def factory():
        return FakeSession()

    def fake_add_frame(session_id, frame, database_session=None):
        thread_ids["used"] = threading.get_ident()
        assert session_id == "test-session"
        assert frame == "test-frame"
        assert isinstance(database_session, FakeSession)
        return {"status": "ok"}

    monkeypatch.setattr(
        sessions_api.session_service.session_manager,
        "add_frame",
        fake_add_frame,
    )

    async def run():
        return await run_in_threadpool(
            sessions_api._process_frame_with_session,
            factory,
            "test-session",
            "test-frame",
        )

    result = asyncio.run(run())

    assert result == {"status": "ok"}
    assert thread_ids["created"] != main_thread
    assert thread_ids["created"] == thread_ids["used"]
    assert thread_ids["used"] == thread_ids["closed"]

def _token(api_client, username="stream-therapist", patient_id=None):
    from src.database.repositories import assignment_repository

    session = api_client.app.state.database_session_factory()
    try:
        user = auth_service.create_user(
            session, username, "long-test-password-123", "therapist"
        )
        if patient_id is not None:
            assignment_repository.assign_therapist(
                session, patient_id=patient_id,
                therapist_user_id=user["user_id"], assigned_by_user_id=2,
            )
        return auth_service.issue_token(user)["access_token"]
    finally:
        session.close()


def test_stream_rejects_invalid_token(api_client):
    with pytest.raises(WebSocketDisconnect) as closed:
        with api_client.websocket_connect("/api/v1/sessions/not-a-session/stream") as ws:
            ws.send_json({"type": "authenticate", "access_token": "invalid"})
            ws.receive_json()
    assert closed.value.code == 4401


def test_stream_requires_authentication_message(api_client):
    with pytest.raises(WebSocketDisconnect) as closed:
        with api_client.websocket_connect("/api/v1/sessions/not-a-session/stream") as ws:
            ws.send_json({"type": "unexpected"})
            ws.receive_json()
    assert closed.value.code == 4401


def test_stream_rejects_unknown_session_after_authentication(api_client):
    token = _token(api_client)
    with pytest.raises(WebSocketDisconnect) as closed:
        with api_client.websocket_connect("/api/v1/sessions/not-a-session/stream") as ws:
            ws.send_json({"type": "authenticate", "access_token": token})
            ws.receive_json()
    assert closed.value.code == 4404


def test_stream_returns_analysis_and_enforces_rate_limit(api_client, monkeypatch):
    monkeypatch.setenv("NARS_WS_MAX_FRAMES_PER_SECOND", "1")
    monkeypatch.setenv("NARS_WS_MAX_MESSAGE_BYTES", "1024")
    # Create a patient and approved exercise prescription through the public API.
    patient = api_client.post(
        "/api/v1/patients", json={"name": "WebSocket Stream Patient"}
    ).json()
    patient_id = patient["patient_id"]
    api_client.post(
        f"/api/v1/patients/{patient_id}/affected-areas",
        json={"side": "LEFT", "body_region": "Upper Limb", "joint": "Shoulder"},
    )
    assessment = api_client.post(
        f"/api/v1/patients/{patient_id}/assessments",
        json={
            "diagnosis": "Stroke",
            "impairment": "Reduced ROM",
            "baseline_rom": 80,
        },
    ).json()
    recommendation = api_client.post(
        f"/api/v1/patients/{patient_id}/recommendations/generate",
        json={"assessment_id": assessment["assessment_id"]},
    ).json()
    from src.exercises.catalogue import get_exercise_config
    config = get_exercise_config(recommendation["exercise_id"])
    approved = api_client.post(
        f"/api/v1/recommendations/{recommendation['recommendation_id']}/approve",
        json={
            "reviewer": "Stream Test Therapist",
            "exercise_id": config.exercise_id,
            "parameters": config.default_parameters(),
        },
    )
    assert approved.status_code == 200

    started = api_client.post(
        "/api/v1/sessions", json={"patient_id": patient_id}
    )
    assert started.status_code == 201
    session_id = started.json()["session_id"]
    token = _token(api_client, "streaming-therapist", patient_id=patient_id)

    # Reject oversized client messages before parsing or schema validation.
    with api_client.websocket_connect(
        f"/api/v1/sessions/{session_id}/stream"
    ) as ws:
        ws.send_json({"type": "authenticate", "access_token": token})
        assert ws.receive_json()["type"] == "authenticated"
        ws.send_text("x" * 2048)
        assert ws.receive_json()["code"] == "message_too_large"
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
        assert closed.value.code == 1009

    with api_client.websocket_connect(
        f"/api/v1/sessions/{session_id}/stream"
    ) as ws:
        ws.send_json({"type": "authenticate", "access_token": token})
        assert ws.receive_json()["type"] == "authenticated"
        ws.send_json({
            "type": "frame",
            "frame": {"timestamp_s": 0.0, "pose_landmarks": None},
        })
        result = ws.receive_json()
        assert result["type"] == "analysis"
        assert result["data"]["status"] == "no_pose"
        assert result["data"]["reps"] == 0
        ws.send_json({
            "type": "frame",
            "frame": {"timestamp_s": 1.0, "pose_landmarks": None},
        })
        assert ws.receive_json()["code"] == "rate_limit_exceeded"
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
        assert closed.value.code == 4429

    cancelled = api_client.delete(f"/api/v1/sessions/{session_id}")
    assert cancelled.status_code == 200

def test_stream_rejects_unassigned_therapist_for_session(api_client):
    patient = api_client.post(
        "/api/v1/patients", json={"name": "WebSocket Access Isolation Patient"}
    ).json()
    patient_id = patient["patient_id"]
    api_client.post(
        f"/api/v1/patients/{patient_id}/affected-areas",
        json={"side": "LEFT", "body_region": "Upper Limb", "joint": "Shoulder"},
    )
    assessment = api_client.post(
        f"/api/v1/patients/{patient_id}/assessments",
        json={"diagnosis": "Stroke", "impairment": "Reduced ROM", "baseline_rom": 80},
    ).json()
    recommendation = api_client.post(
        f"/api/v1/patients/{patient_id}/recommendations/generate",
        json={"assessment_id": assessment["assessment_id"]},
    ).json()
    from src.exercises.catalogue import get_exercise_config
    config = get_exercise_config(recommendation["exercise_id"])
    approved = api_client.post(
        f"/api/v1/recommendations/{recommendation['recommendation_id']}/approve",
        json={
            "reviewer": "Stream Isolation Test",
            "exercise_id": config.exercise_id,
            "parameters": config.default_parameters(),
        },
    )
    assert approved.status_code == 200

    started = api_client.post(
        "/api/v1/sessions", json={"patient_id": patient_id}
    )
    assert started.status_code == 201
    session_id = started.json()["session_id"]
    token = _token(api_client, "unassigned-stream-therapist")

    with pytest.raises(WebSocketDisconnect) as closed:
        with api_client.websocket_connect(
            f"/api/v1/sessions/{session_id}/stream"
        ) as ws:
            ws.send_json({"type": "authenticate", "access_token": token})
            ws.receive_json()
    assert closed.value.code == 4404

    cancelled = api_client.delete(f"/api/v1/sessions/{session_id}")
    assert cancelled.status_code == 200

