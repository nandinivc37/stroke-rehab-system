"""API contract tests for adaptive decision support and therapist review."""

from src.adaptation import workflow
from src.api.dependencies import get_current_user


def test_adaptation_routes_are_registered(api_client):
    response = api_client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    assert "/api/v1/patients/{patient_id}/sessions/{session_id}/adaptation/evaluate" in paths
    assert "/api/v1/patients/{patient_id}/adaptation/pending" in paths
    assert "/api/v1/patients/{patient_id}/adaptation/history" in paths
    assert "/api/v1/adaptation/{proposal_id}/approve" in paths
    assert "/api/v1/adaptation/{proposal_id}/reject" in paths


def test_adaptation_evaluation_delegates_to_existing_workflow(
    api_client, monkeypatch
):
    patient = api_client.post(
        "/api/v1/patients", json={"name": "Synthetic Adaptation Patient"}
    ).json()
    patient_id = patient["patient_id"]

    expected = {
        "action": "MAINTAIN",
        "feedback": "Continue at the same settings.",
        "decision": "MAINTAIN",
        "rationale": "Synthetic policy result",
        "decision_id": 12,
        "proposal_id": None,
        "previous_parameters": {"target_reps": 5},
        "proposed_parameters": {"target_reps": 5},
        "next_attempt_parameters": {"target_reps": 5},
    }
    monkeypatch.setattr(
        "src.services.adaptation_service.workflow.propose_after_session",
        lambda received_patient, received_session, **kwargs: expected
        if (received_patient, received_session) == (patient_id, 91)
        else None,
    )

    response = api_client.post(
        f"/api/v1/patients/{patient_id}/sessions/91/adaptation/evaluate"
    )
    assert response.status_code == 200
    assert response.json() == expected


def test_adaptation_evaluation_rejects_unmatched_session(api_client, monkeypatch):
    patient = api_client.post(
        "/api/v1/patients", json={"name": "Synthetic Unmatched Patient"}
    ).json()
    monkeypatch.setattr(
        "src.services.adaptation_service.workflow.propose_after_session",
        lambda *_, **__: None,
    )

    response = api_client.post(
        f"/api/v1/patients/{patient['patient_id']}/sessions/999/adaptation/evaluate"
    )
    assert response.status_code == 409


def test_adaptation_review_requires_reviewer(api_client):
    api_client.app.dependency_overrides[get_current_user] = lambda: {
        "user_id": 2, "username": "test-admin", "role": "admin", "is_active": True,
    }
    response = api_client.post(
        "/api/v1/adaptation/5/approve",
        json={"reviewer": "", "note": "Review"},
    )
    assert response.status_code == 422


def test_adaptation_approval_and_rejection_delegate_to_workflow(
    api_client, monkeypatch
):
    calls = []

    def fake_review(proposal_id, approve, reviewer, note="", database_session=None):
        calls.append((proposal_id, approve, reviewer, note))
        return "APPROVED" if approve else "REJECTED"

    monkeypatch.setattr(workflow, "review_proposal", fake_review)
    api_client.app.dependency_overrides[get_current_user] = lambda: {
        "user_id": 2, "username": "test-admin", "role": "admin", "is_active": True,
    }

    approved = api_client.post(
        "/api/v1/adaptation/5/approve",
        json={"reviewer": "Synthetic Therapist", "note": "Approved in test"},
    )
    rejected = api_client.post(
        "/api/v1/adaptation/6/reject",
        json={"reviewer": "Synthetic Therapist", "note": "Rejected in test"},
    )

    assert approved.status_code == 200
    assert approved.json()["status"] == "APPROVED"
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "REJECTED"
    assert calls == [
        (5, True, "test-admin", "Approved in test"),
        (6, False, "test-admin", "Rejected in test"),
    ]


def test_adaptation_pending_and_history_require_existing_patient(api_client):
    assert api_client.get("/api/v1/patients/999999/adaptation/pending").status_code == 404
    assert api_client.get("/api/v1/patients/999999/adaptation/history").status_code == 404



def test_approving_adaptation_supersedes_previous_prescription_atomically(api_client):
    import json
    from datetime import datetime

    from src.database.models import (
        AdaptationDecision,
        ClinicalAssessment,
        ExerciseRecommendation,
        Patient,
    )
    from src.database.repositories import adaptation_repository

    factory = api_client.app.state.database_session_factory
    session = factory()
    try:
        patient = Patient(name="Adaptive approval transaction patient")
        session.add(patient)
        session.flush()

        assessment = ClinicalAssessment(
            patient_id=patient.patient_id,
            diagnosis="Stroke",
            impairment="Reduced ROM",
            assessment_date=datetime.now(),
        )
        session.add(assessment)
        session.flush()

        previous = ExerciseRecommendation(
            patient_id=patient.patient_id,
            assessment_id=assessment.assessment_id,
            exercise="Shoulder Flexion",
            difficulty="Initial",
            reason="Initial therapist-approved prescription",
            status="APPROVED",
            created_at=datetime.now(),
            approved_at=datetime.now(),
            exercise_id="shoulder_flexion",
            affected_side="LEFT",
            parameters_json=json.dumps({"target_reps": 8, "target_range": 70}),
            source="ASSESSMENT",
            reviewed_by="test-therapist",
        )
        session.add(previous)
        session.flush()

        decision = AdaptationDecision(
            patient_id=patient.patient_id,
            exercise_id="shoulder_flexion",
            affected_side="LEFT",
            session_id=None,
            policy_version="test-policy",
            decision="INCREASE",
            rationale="Synthetic approval transaction test",
            inputs_json="{}",
            previous_parameters_json=json.dumps(
                {"target_reps": 8, "target_range": 70}
            ),
            proposed_parameters_json=json.dumps(
                {"target_reps": 10, "target_range": 70}
            ),
            previous_recommendation_id=previous.recommendation_id,
            created_at=datetime.now(),
        )
        session.add(decision)
        session.flush()

        proposal = ExerciseRecommendation(
            patient_id=patient.patient_id,
            assessment_id=assessment.assessment_id,
            exercise="Shoulder Flexion",
            difficulty="Adaptive",
            reason="Synthetic proposed progression",
            status="PENDING",
            created_at=datetime.now(),
            exercise_id="shoulder_flexion",
            affected_side="LEFT",
            parameters_json=json.dumps(
                {"target_reps": 10, "target_range": 70}
            ),
            source="ADAPTATION",
            adaptation_decision_id=decision.decision_id,
        )
        session.add(proposal)
        session.flush()
        decision.proposed_recommendation_id = proposal.recommendation_id
        session.commit()

        proposal_id = proposal.recommendation_id
        previous_id = previous.recommendation_id

        result = adaptation_repository.review_proposal(
            session,
            proposal_id,
            status="APPROVED",
            reviewer="test-therapist",
            note="Approve and retire prior prescription",
        )
        assert result == "APPROVED"

        session.expire_all()
        assert session.get(ExerciseRecommendation, previous_id).status == "SUPERSEDED"
        assert session.get(ExerciseRecommendation, proposal_id).status == "APPROVED"
        approved = session.query(ExerciseRecommendation).filter_by(
            patient_id=patient.patient_id, status="APPROVED"
        ).all()
        assert [row.recommendation_id for row in approved] == [proposal_id]
    finally:
        session.close()
