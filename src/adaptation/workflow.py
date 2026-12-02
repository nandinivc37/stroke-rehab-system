"""
Adaptive loop persistence:

    session saved -> adaptive controller (controller.decide: attempt gate,
                     attempt check, policy.evaluate, safety guard)
                  -> record decision, action and patient feedback
                  -> (if parameters would change) PENDING prescription
    therapist approves -> APPROVED prescription
    next session -> rehab page loads the latest APPROVED prescription

Every evaluation is stored in adaptation_decisions with its inputs,
previous parameters, decision, rationale and proposed parameters,
including MAINTAIN / INSUFFICIENT_DATA outcomes.
"""

import json

from src.adaptation.controller import (
    ControllerConfig,
    compensation_from_session,
    decide,
)
from src.adaptation.policy import POLICY_VERSION, PolicyConfig
from src.database import db
from src.database.repositories import adaptation_repository
from src.exercises.catalogue import get_exercise_config

from sqlalchemy import select
from src.database.models import ExerciseRecommendation, RehabSession

STATUS_PENDING = "PENDING"
STATUS_APPROVED = "APPROVED"
STATUS_REJECTED = "REJECTED"
STATUS_SUPERSEDED = "SUPERSEDED"


class AdaptationError(RuntimeError):
    pass


def _active_prescription(patient_id, database_session=None):
    """Return the latest approved prescription in the selected DB backend."""
    if database_session is None:
        return db.get_active_prescription(patient_id)

    row = database_session.scalars(
        select(ExerciseRecommendation)
        .where(
            ExerciseRecommendation.patient_id == patient_id,
            ExerciseRecommendation.status == STATUS_APPROVED,
        )
        .order_by(ExerciseRecommendation.recommendation_id.desc())
        .limit(1)
    ).first()
    if row is None:
        return None

    prescription = {
        column.name: getattr(row, column.name)
        for column in ExerciseRecommendation.__table__.columns
    }
    try:
        prescription["parameters"] = json.loads(
            prescription.get("parameters_json") or "{}"
        )
    except (TypeError, ValueError):
        prescription["parameters"] = {}
    return prescription


def _patient_sessions(
    patient_id, database_session=None, exercise_id=None, side=None
):
    """Return a patient's sessions as dictionaries for the controller."""
    if database_session is None:
        return db.get_sessions(patient_id, exercise_id, side)

    statement = select(RehabSession).where(
        RehabSession.patient_id == patient_id
    )
    if exercise_id is not None:
        statement = statement.where(RehabSession.exercise_id == exercise_id)
    if side is not None:
        statement = statement.where(RehabSession.affected_side == side)
    statement = statement.order_by(
        RehabSession.session_date, RehabSession.session_id
    )
    rows = database_session.scalars(statement).all()
    return [
        {
            column.name: getattr(row, column.name)
            for column in RehabSession.__table__.columns
        }
        for row in rows
    ]


def propose_after_session(patient_id, session_id, policy=None, database_session=None):
    """
    Run the adaptive controller after a saved session (one attempt).

    Returns a dict: action, feedback, decision, rationale, decision_id,
    proposal_id (None unless a parameter change is proposed),
    previous/proposed parameters and next_attempt_parameters.
    Returns None when the session has no supported active prescription.
    """

    prescription = _active_prescription(patient_id, database_session)

    if prescription is None:
        return None

    exercise = get_exercise_config(
        prescription.get("exercise_id") or prescription["exercise"]
    )

    if exercise is None or not exercise.implemented:
        return None

    session = next(
        (s for s in _patient_sessions(patient_id, database_session)
         if str(s["session_id"]) == str(session_id)),
        None,
    )

    if session is None or session.get("exercise_id") != exercise.exercise_id:
        return None

    side = session["affected_side"]
    history = _patient_sessions(
        patient_id, database_session, exercise.exercise_id, side
    )

    # Compensation columns are recorded as context only (all NULL while
    # no validated classifier exists); the controller never uses them.
    result = decide(
        exercise, prescription["parameters"], session, history,
        compensation=compensation_from_session(session),
        config=ControllerConfig(policy=policy or PolicyConfig()),
    )
    inputs = dict(result.policy_inputs)
    inputs["controller"] = {
        k: v for k, v in result.to_dict().items() if k != "policy_inputs"
    }

    proposal = None
    if result.requires_approval:
        proposal = {
            "assessment_id": prescription["assessment_id"],
            "exercise": exercise.display_name,
            "difficulty": prescription["difficulty"],
            "reason": f"{result.decision}: {result.reason}",
        }

    if database_session is None:
        conn = db.get_connection()
        try:
            cursor = conn.execute("""
                INSERT INTO adaptation_decisions(
                    patient_id, exercise_id, affected_side, session_id,
                    policy_version, decision, rationale, inputs_json,
                    previous_parameters_json, proposed_parameters_json,
                    previous_recommendation_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                patient_id, exercise.exercise_id, side, session_id,
                POLICY_VERSION, result.decision, result.reason,
                json.dumps(inputs, sort_keys=True, default=str),
                json.dumps(result.previous_parameters, sort_keys=True),
                json.dumps(result.proposed_parameters, sort_keys=True),
                prescription["recommendation_id"],
            ))
            decision_id = cursor.lastrowid
            proposal_id = None
            if proposal is not None:
                conn.execute("""
                    UPDATE exercise_recommendations SET status = ?
                    WHERE patient_id = ? AND source = 'ADAPTATION' AND status = ?
                """, (STATUS_SUPERSEDED, patient_id, STATUS_PENDING))
                cursor = conn.execute("""
                    INSERT INTO exercise_recommendations(
                        patient_id, assessment_id, exercise, difficulty, reason,
                        status, exercise_id, affected_side, parameters_json,
                        source, adaptation_decision_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ADAPTATION', ?)
                """, (
                    patient_id, proposal["assessment_id"], proposal["exercise"],
                    proposal["difficulty"], proposal["reason"], STATUS_PENDING,
                    exercise.exercise_id, side,
                    json.dumps(result.proposed_parameters, sort_keys=True), decision_id,
                ))
                proposal_id = cursor.lastrowid
                conn.execute(
                    "UPDATE adaptation_decisions SET proposed_recommendation_id = ? WHERE decision_id = ?",
                    (proposal_id, decision_id),
                )
            conn.commit()
        finally:
            conn.close()
    else:
        decision_id, proposal_id = adaptation_repository.record_decision(
            database_session, patient_id=patient_id,
            exercise_id=exercise.exercise_id, affected_side=side,
            session_id=session_id, policy_version=POLICY_VERSION,
            decision=result.decision, rationale=result.reason, inputs=inputs,
            previous_parameters=result.previous_parameters,
            proposed_parameters=result.proposed_parameters,
            previous_recommendation_id=prescription["recommendation_id"],
            proposal=proposal,
        )

    return {
        "action": result.action,
        "feedback": result.feedback,
        "decision": result.decision,
        "rationale": result.reason,
        "decision_id": decision_id,
        "proposal_id": proposal_id,
        "previous_parameters": result.previous_parameters,
        "proposed_parameters": result.proposed_parameters,
        "next_attempt_parameters": result.next_attempt_parameters,
    }


def pending_proposals(patient_id, database_session=None):
    if database_session is not None:
        return adaptation_repository.list_pending_proposals(database_session, patient_id)
    conn = db.get_connection()
    try:
        cursor = conn.execute("""
            SELECT r.recommendation_id, r.exercise, r.exercise_id,
                   r.affected_side, r.parameters_json, r.reason,
                   r.created_at, d.decision, d.previous_parameters_json,
                   d.previous_recommendation_id
            FROM exercise_recommendations r
            JOIN adaptation_decisions d ON d.decision_id = r.adaptation_decision_id
            WHERE r.patient_id = ? AND r.source = 'ADAPTATION' AND r.status = ?
            ORDER BY r.recommendation_id DESC
        """, (patient_id, STATUS_PENDING))
        columns = [c[0] for c in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]
    finally:
        conn.close()


def decision_history(patient_id, database_session=None):
    if database_session is not None:
        return adaptation_repository.list_decision_history(database_session, patient_id)
    conn = db.get_connection()
    try:
        cursor = conn.execute("""
            SELECT d.*, r.status AS proposal_status, r.reviewed_by
            FROM adaptation_decisions d LEFT JOIN exercise_recommendations r
              ON r.recommendation_id = d.proposed_recommendation_id
            WHERE d.patient_id = ? ORDER BY d.decision_id DESC
        """, (patient_id,))
        columns = [c[0] for c in cursor.description]
        rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
    finally:
        conn.close()
    for row in rows:
        try:
            controller = json.loads(row["inputs_json"] or "{}").get("controller") or {}
        except (TypeError, ValueError, AttributeError):
            controller = {}
        row["action"] = controller.get("action")
        row["feedback"] = controller.get("feedback")
    return rows


def review_proposal(proposal_id, approve, reviewer, note="", database_session=None):
    """Review a pending proposal; the active-prescription basis is rechecked."""
    if not reviewer or not reviewer.strip():
        raise AdaptationError("A reviewer name is required.")

    if database_session is not None:
        proposal = adaptation_repository.get_adaptation_proposal(database_session, proposal_id)
        if proposal is None:
            raise AdaptationError("Adaptation proposal not found.")
        if proposal["status"] != STATUS_PENDING:
            raise AdaptationError(f"Proposal is already {proposal['status'].lower()}.")
        if approve:
            active = _active_prescription(proposal["patient_id"], database_session)
            if active is None or active["recommendation_id"] != proposal["previous_recommendation_id"]:
                raise AdaptationError(
                    "The prescription this proposal was based on is no longer active. "
                    "Reject it; a new proposal will follow the next session."
                )
        new_status = STATUS_APPROVED if approve else STATUS_REJECTED
        try:
            adaptation_repository.review_proposal(
                database_session, proposal_id, status=new_status,
                reviewer=reviewer, note=note,
            )
        except RuntimeError as exc:
            raise AdaptationError(str(exc)) from exc
        return new_status

    conn = db.get_connection()
    try:
        row = conn.execute("""
            SELECT r.patient_id, r.status, d.previous_recommendation_id
            FROM exercise_recommendations r JOIN adaptation_decisions d
              ON d.decision_id = r.adaptation_decision_id
            WHERE r.recommendation_id = ? AND r.source = 'ADAPTATION'
        """, (proposal_id,)).fetchone()
    finally:
        conn.close()
    if row is None:
        raise AdaptationError("Adaptation proposal not found.")
    patient_id, status, based_on = row
    if status != STATUS_PENDING:
        raise AdaptationError(f"Proposal is already {status.lower()}.")
    if approve:
        active = db.get_active_prescription(patient_id)
        if active is None or active["recommendation_id"] != based_on:
            raise AdaptationError(
                "The prescription this proposal was based on is no longer active. "
                "Reject it; a new proposal will follow the next session."
            )
    new_status = STATUS_APPROVED if approve else STATUS_REJECTED
    conn = db.get_connection()
    try:
        # Keep the legacy SQLite desktop path behaviorally aligned with
        # the SQLAlchemy API path: retire the exact prescription this proposal
        # replaces and approve the proposal in one transaction.
        if approve:
            retired = conn.execute("""
                UPDATE exercise_recommendations
                SET status = ?
                WHERE recommendation_id = ? AND patient_id = ?
                  AND status = ?
            """, (STATUS_SUPERSEDED, based_on, patient_id, STATUS_APPROVED))
            if retired.rowcount != 1:
                raise AdaptationError(
                    "The active prescription changed during review."
                )

        cursor = conn.execute("""
            UPDATE exercise_recommendations SET status = ?,
                approved_at = CASE WHEN ? = 'APPROVED' THEN CURRENT_TIMESTAMP ELSE approved_at END,
                reviewed_by = ?, review_note = ?
            WHERE recommendation_id = ? AND status = ? AND source = 'ADAPTATION'
        """, (new_status, new_status, reviewer.strip(), note, proposal_id, STATUS_PENDING))
        if cursor.rowcount != 1:
            raise AdaptationError("Proposal is no longer pending.")
        conn.commit()
    finally:
        conn.close()
    return new_status




__all__ = [
    "POLICY_VERSION",
    "AdaptationError",
    "decision_history",
    "pending_proposals",
    "propose_after_session",
    "review_proposal",
]
