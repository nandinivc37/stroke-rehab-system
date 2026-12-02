"""Tests for patient and affected-area API endpoints."""

from fastapi import HTTPException
from sqlalchemy import select

from src.api.dependencies import get_current_user
from src.database.models import Patient
from src.database.repositories import assignment_repository


def test_create_and_get_patient(api_client):
    created = api_client.post(
        "/api/v1/patients",
        json={
            "name": "Synthetic Test Patient",
            "age": 58,
            "gender": "Other",
            "therapist": "Test Therapist",
            "notes": "Synthetic test data only",
        },
    )

    assert created.status_code == 201
    patient = created.json()
    assert patient["patient_id"] > 0
    assert patient["name"] == "Synthetic Test Patient"

    fetched = api_client.get(f"/api/v1/patients/{patient['patient_id']}")
    assert fetched.status_code == 200
    assert fetched.json() == patient


def test_list_patients(api_client):
    api_client.post("/api/v1/patients", json={"name": "Patient One"})
    response = api_client.get("/api/v1/patients")

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["name"] == "Patient One"


def test_blank_patient_name_is_rejected(api_client):
    response = api_client.post("/api/v1/patients", json={"name": "   "})

    assert response.status_code == 422


def test_missing_patient_returns_404(api_client):
    response = api_client.get("/api/v1/patients/987654")

    assert response.status_code == 404


def test_create_and_list_affected_areas(api_client):
    patient = api_client.post(
        "/api/v1/patients", json={"name": "Synthetic Area Patient"}
    ).json()
    patient_id = patient["patient_id"]

    created = api_client.post(
        f"/api/v1/patients/{patient_id}/affected-areas",
        json={
            "side": "LEFT",
            "body_region": "Arm",
            "joint": "Shoulder",
            "notes": "Synthetic affected-area test",
        },
    )

    assert created.status_code == 201
    assert created.json()["body_region"] == "Upper Limb"

    second = api_client.post(
        f"/api/v1/patients/{patient_id}/affected-areas",
        json={
            "side": "RIGHT",
            "body_region": "Upper Limb",
            "joint": "Elbow",
            "notes": "Second synthetic area",
        },
    )
    assert second.status_code == 201

    listed = api_client.get(f"/api/v1/patients/{patient_id}/affected-areas")
    assert listed.status_code == 200
    assert len(listed.json()) == 2
    assert listed.json()[0]["side"] == "LEFT"
    assert listed.json()[0]["body_region"] == "Upper Limb"
    assert listed.json()[1]["side"] == "RIGHT"


def test_affected_areas_for_missing_patient_returns_404(api_client):
    response = api_client.get("/api/v1/patients/987654/affected-areas")

    assert response.status_code == 404



def test_patient_and_initial_assignment_roll_back_together(api_client, monkeypatch):
    def fail_assignment(*args, **kwargs):
        raise HTTPException(status_code=409, detail="Synthetic assignment failure.")

    monkeypatch.setattr(
        assignment_repository, "assign_therapist", fail_assignment
    )

    response = api_client.post(
        "/api/v1/patients",
        json={"name": "Must Roll Back Patient"},
    )

    assert response.status_code == 409
    factory = api_client.app.state.database_session_factory
    session = factory()
    try:
        persisted = session.scalars(
            select(Patient).where(Patient.name == "Must Roll Back Patient")
        ).first()
        assert persisted is None
    finally:
        session.close()


def test_admin_assignment_to_missing_patient_returns_404(api_client):
    api_client.app.dependency_overrides[get_current_user] = lambda: {
        "user_id": 2,
        "username": "test-admin",
        "role": "admin",
        "is_active": True,
    }
    try:
        response = api_client.put("/api/v1/patients/987654/therapists/1")
        assert response.status_code == 404
        assert response.json()["detail"] == "Patient was not found."
    finally:
        api_client.app.dependency_overrides[get_current_user] = lambda: {
            "user_id": 1,
            "username": "test-therapist",
            "role": "therapist",
            "is_active": True,
        }


def test_therapist_cannot_access_another_therapists_patient(api_client):
    patient_response = api_client.post(
        "/api/v1/patients", json={"name": "Assigned To Original Therapist"}
    )
    assert patient_response.status_code == 201
    patient_id = patient_response.json()["patient_id"]

    # A different authenticated therapist has no assignment for this patient.
    api_client.app.dependency_overrides[get_current_user] = lambda: {
        "user_id": 3,
        "username": "other-therapist",
        "role": "therapist",
        "is_active": True,
    }

    assert api_client.get("/api/v1/patients").json() == []
    assert api_client.get(f"/api/v1/patients/{patient_id}").status_code == 404
    assert (
        api_client.get(
            f"/api/v1/patients/{patient_id}/affected-areas"
        ).status_code
        == 404
    )

    # Administrators retain cross-patient access.
    api_client.app.dependency_overrides[get_current_user] = lambda: {
        "user_id": 2,
        "username": "test-admin",
        "role": "admin",
        "is_active": True,
    }
    admin_response = api_client.get(f"/api/v1/patients/{patient_id}")
    assert admin_response.status_code == 200
    assert admin_response.json()["patient_id"] == patient_id

