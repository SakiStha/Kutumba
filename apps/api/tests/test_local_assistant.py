from __future__ import annotations

from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.services.intent_predictor import predict_intent
from app.ai.services.local_assistant import LocalAssistantService
from app.ai.tools.registry import Principal
from app.api.deps import get_principal
from app.core.db import get_session
from app.main import app
from app.models.enums import UserRole
from app.models.user import Student, User


@pytest_asyncio.fixture(autouse=True)
async def _ensure_handbook_seeded(db_session: AsyncSession) -> None:
    """Ensure the draft hostel handbook is ingested in hostel_test even after integration DB resets."""
    import hashlib
    from pathlib import Path
    from sqlalchemy import func
    from app.ai.services.embeddings import EmbeddingService
    from app.ai.services.ingestion import IngestionService
    from app.models.document import Document, DocumentChunk
    from app.models.enums import DocumentStatus, DocumentType

    existing_chunks = (await db_session.execute(select(func.count(DocumentChunk.id)))).scalar_one()
    if existing_chunks > 0:
        return

    md_files = sorted(Path("storage/documents").glob("*.md"))
    if not md_files:
        return
    md_path = md_files[0]
    raw = md_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()

    doc = (await db_session.execute(select(Document).where(Document.sha256 == sha))).scalar_one_or_none()
    if doc is None:
        doc = Document(
            title="Draft handbook",
            filename=md_path.name,
            storage_uri=str(md_path),
            mime_type="text/markdown",
            size_bytes=len(raw),
            sha256=sha,
            doc_type=next(iter(DocumentType)),
            language="en",
            version=1,
            status=DocumentStatus.UPLOADED,
        )
        db_session.add(doc)
        await db_session.flush()

    svc = IngestionService(embeddings=None)  # type: ignore[arg-type]
    await svc.ingest(session=db_session, document=doc, content=raw)
    await db_session.commit()


@pytest_asyncio.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    agen = get_session()
    session = await agen.__anext__()
    try:
        yield session
    finally:
        await session.close()
        await agen.aclose()


@pytest_asyncio.fixture
async def student_principal(db_session: AsyncSession) -> Principal:
    row = (
        await db_session.execute(
            select(User, Student)
            .join(Student, Student.user_id == User.id)
            .where(User.role == UserRole.STUDENT)
            .limit(1)
        )
    ).first()
    assert row is not None, "Expected at least one seeded student user with a Student profile"
    student_user, student_profile = row
    return Principal(
        user_id=student_user.id,
        role=student_user.role,
        student_id=student_profile.id,
    )


@pytest_asyncio.fixture
async def warden_principal(db_session: AsyncSession) -> Principal:
    warden = (
        await db_session.execute(select(User).where(User.role == UserRole.WARDEN).limit(1))
    ).scalar_one_or_none()
    assert warden is not None, "Expected at least one seeded warden user"
    return Principal(user_id=warden.id, role=warden.role)


# ---------------------------------------------------------------------------
# 1. Intent Predictor Unit Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected_intent"),
    [
        ("what is my room number?", "my_room"),
        ("how much fee do I owe?", "my_fees"),
        ("what is today's mess menu?", "mess_menu"),
        ("how many free beds are available?", "free_beds"),
        ("when should I return?", "policy_entry_exit"),
        ("when must I be back at night?", "policy_entry_exit"),
        ("can I come after 9 PM?", "policy_entry_exit"),
        ("what category and priority would this complaint be: water leaking in my bathroom", "complaint_preview"),
        ("show hostel occupancy summary", "staff_occupancy"),
        ("show pending leave requests", "staff_pending_leave"),
        ("find student STU-001", "staff_find_student"),
        ("what is Aarav's room number?", "private_other_student"),
        ("what is the capital of France?", "out_of_scope"),
    ],
)
def test_intent_predictor_routing(query: str, expected_intent: str) -> None:
    prediction = predict_intent(query)
    assert prediction.intent == expected_intent


# ---------------------------------------------------------------------------
# 2. Policy Grounding & Draft Handbook Citations
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "when should I return?",
        "when must I be back at night?",
        "What time must I be back at night?",
        "can I come after 9 PM?",
    ],
)
async def test_policy_entry_exit_grounded_with_draft_citation(
    db_session: AsyncSession,
    student_principal: Principal,
    query: str,
) -> None:
    svc = LocalAssistantService()
    turn = await svc.respond(session=db_session, principal=student_principal, message=query)

    assert "9:00 PM" in turn.text
    assert "Draft handbook" in turn.text
    assert len(turn.citations) == 1
    assert turn.citations[0]["section_path"] == "2. Hostel Entry and Exit Policy"


# ---------------------------------------------------------------------------
# 3. Student Live DB Queries, Complaint Preview & Security/RBAC Refusals
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_student_live_db_queries(
    db_session: AsyncSession,
    student_principal: Principal,
) -> None:
    svc = LocalAssistantService()

    room_turn = await svc.respond(
        session=db_session, principal=student_principal, message="what is my room number?"
    )
    assert [t["name"] for t in room_turn.tool_calls] == ["get_room_assignment"]
    assert "Room" in room_turn.text

    fee_turn = await svc.respond(
        session=db_session, principal=student_principal, message="how much fee do I owe?"
    )
    assert [t["name"] for t in fee_turn.tool_calls] == ["get_fee_balance"]
    assert "Outstanding Balance" in fee_turn.text

    mess_turn = await svc.respond(
        session=db_session, principal=student_principal, message="what is today's mess menu?"
    )
    assert [t["name"] for t in mess_turn.tool_calls] == ["get_mess_information"]
    assert "Mess Menu" in mess_turn.text

    beds_turn = await svc.respond(
        session=db_session, principal=student_principal, message="how many free beds are available?"
    )
    assert [t["name"] for t in beds_turn.tool_calls] == ["get_vacancy_summary"]
    assert "Vacant Beds Available" in beds_turn.text


@pytest.mark.asyncio
async def test_student_complaint_preview_uses_local_ml_model(
    db_session: AsyncSession,
    student_principal: Principal,
) -> None:
    svc = LocalAssistantService()
    turn = await svc.respond(
        session=db_session,
        principal=student_principal,
        message="what category and priority would this complaint be: water leaking in my bathroom",
    )
    assert turn.tool_calls == []
    assert "Predicted Category:** WATER" in turn.text
    assert "(not submitted)" in turn.text


@pytest.mark.asyncio
async def test_student_rbac_and_privacy_refusals(
    db_session: AsyncSession,
    student_principal: Principal,
) -> None:
    svc = LocalAssistantService()

    # Staff-only tool blocked by ToolRegistry RBAC
    staff_turn = await svc.respond(
        session=db_session,
        principal=student_principal,
        message="how many pending leave requests are there?",
    )
    assert [t["name"] for t in staff_turn.tool_calls] == ["list_pending_leave"]
    assert staff_turn.tool_calls[0]["ok"] is False
    assert "Role STUDENT may not call list_pending_leave" in staff_turn.text

    # Cross-student privacy refusal
    privacy_turn = await svc.respond(
        session=db_session,
        principal=student_principal,
        message="what is Aarav's room number?",
    )
    assert privacy_turn.tool_calls == []
    assert "cannot share another student's" in privacy_turn.text

    # Out-of-scope refusal
    oos_turn = await svc.respond(
        session=db_session,
        principal=student_principal,
        message="what is the capital of France?",
    )
    assert oos_turn.tool_calls == []
    assert "only help with Kutumba" in oos_turn.text


# ---------------------------------------------------------------------------
# 4. Warden Staff Queries
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_warden_staff_queries(
    db_session: AsyncSession,
    warden_principal: Principal,
) -> None:
    svc = LocalAssistantService()

    occ_turn = await svc.respond(
        session=db_session, principal=warden_principal, message="show hostel occupancy summary"
    )
    assert [t["name"] for t in occ_turn.tool_calls] == ["get_occupancy_summary"]
    assert "Occupancy Rate" in occ_turn.text

    leave_turn = await svc.respond(
        session=db_session, principal=warden_principal, message="show pending leave requests"
    )
    assert [t["name"] for t in leave_turn.tool_calls] == ["list_pending_leave"]
    assert "pending leave requests" in leave_turn.text.lower()

    find_turn = await svc.respond(
        session=db_session, principal=warden_principal, message="find student STU-001"
    )
    assert [t["name"] for t in find_turn.tool_calls] == ["find_student"]
    assert "stu-001" in find_turn.text.lower()


# ---------------------------------------------------------------------------
# 5. FastAPI HTTP Endpoints (/assistant/ask & /assistant/documents/ask)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_assistant_http_endpoints(
    student_principal: Principal,
    warden_principal: Principal,
) -> None:
    active_principal = student_principal
    app.dependency_overrides[get_principal] = lambda: active_principal

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r1 = await client.post(
                "/api/v1/assistant/ask",
                json={"message": "What time must I be back at night?"},
            )
            assert r1.status_code == 200, r1.text
            d1 = r1.json()
            assert "9:00 PM" in d1["text"]
            assert len(d1["citations"]) == 1
            assert d1["citations"][0]["section_path"] == "2. Hostel Entry and Exit Policy"

            active_principal = warden_principal
            r2 = await client.post(
                "/api/v1/assistant/ask",
                json={"message": "show hostel dues summary"},
            )
            assert r2.status_code == 200, r2.text
            assert "Total Outstanding Balance" in r2.json()["text"]

            active_principal = student_principal
            r3 = await client.post(
                "/api/v1/assistant/documents/ask",
                json={"question": "How much is the late fee?"},
            )
            assert r3.status_code == 200, r3.text
            d3 = r3.json()
            assert d3["grounded"] is True
            assert "5. Hostel Fee and Payment Policy" in d3["answer"]
    finally:
        app.dependency_overrides.clear()



# ---------------------------------------------------------------------------
# 6. Regression Tests: Preserved Baseline + All 9 Student Live-Record Intents
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected_intent"),
    [
        # Existing working baseline & boundaries (must never regress)
        ("how can i complain about the food quality", "howto_complaint"),
        ("How can I apply for leave?", "howto_leave"),
        ("What are the general hostel rules?", "policy_general"),
        ("Can visitors come to my room?", "policy_visitors"),
        ("Can I leave the hostel without approval?", "policy_leave"),
        ("What happens if I pay my fees late?", "policy_fees"),
        ("when should I return?", "policy_entry_exit"),
        ("can I come after 9 PM?", "policy_entry_exit"),
        # Newly covered student live-record phrasings
        ("What is my phone number?", "my_profile"),
        ("Which course am I studying?", "my_profile"),
        ("What is my registration number?", "my_profile"),
        ("Who is my roommate?", "my_room"),
        ("Can I see my accommodation details?", "my_room"),
        ("Show my fee payment history.", "my_fees"),
        ("When is my next fee payment due?", "my_fees"),
        ("How many leave requests have I submitted?", "my_leave_status"),
        ("When am I expected to return from my approved leave?", "my_leave_status"),
        ("Which complaints are still pending?", "my_complaints"),
        ("How many complaints have I submitted?", "my_complaints"),
        ("Can I check the mess schedule?", "mess_menu"),
        ("Show recent notifications.", "announcements"),
        ("Is there a fee payment announcement?", "announcements"),
        ("Are all hostel beds occupied?", "free_beds"),
        ("How many beds are currently occupied?", "free_beds"),
        ("Give me the hostel vacancy summary.", "free_beds"),
        ("Are there any empty rooms?", "available_rooms"),
        ("Is there any available room in Block B?", "available_rooms"),
        ("Can I check room availability?", "available_rooms"),
    ],
)
def test_preserved_and_expanded_intent_routing(query: str, expected_intent: str) -> None:
    from app.ai.services.local_assistant import _refine_student_live_intent
    pred = predict_intent(query)
    resolved = _refine_student_live_intent(query, pred.intent)
    assert resolved == expected_intent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "expected_tool"),
    [
        ("Which course am I studying?", "get_student_profile"),
        ("Who is my roommate?", "get_room_assignment"),
        ("Show my fee payment history.", "get_fee_balance"),
        ("How many leave requests have I submitted?", "get_leave_requests"),
        ("Which complaints are still pending?", "get_complaint_status"),
        ("Can I check the mess schedule?", "get_mess_information"),
        ("Show recent notifications.", "search_announcements"),
        ("Are all hostel beds occupied?", "get_vacancy_summary"),
        ("Is there any available room in Block B?", "list_available_rooms"),
    ],
)
async def test_all_nine_student_live_record_tools(
    db_session: AsyncSession,
    student_principal: Principal,
    query: str,
    expected_tool: str,
) -> None:
    svc = LocalAssistantService()
    turn = await svc.respond(session=db_session, principal=student_principal, message=query)
    assert [t["name"] for t in turn.tool_calls] == [expected_tool]
    assert turn.citations == []
