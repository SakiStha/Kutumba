"""Deterministic, grounded local hostel assistant (no external LLM/API)."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy.ext.asyncio import AsyncSession

import app.ai.tools.hostel_tools  # noqa: F401
import app.ai.tools.staff_tools  # noqa: F401
from app.ai.services.chat import AssistantTurn
from app.ai.services.intent_predictor import predict_intent
from app.ai.services.local_predictor import predict as predict_complaint
from app.ai.services.rag import RagAnswer
from app.ai.services.retrieval import RetrievalService, RetrievedChunk
from app.ai.tools.registry import Principal, ToolContext, registry
from app.core.config import get_settings
from app.core.errors import PermissionDeniedError
from app.core.logging import get_logger
from app.models.enums import UserRole

log = get_logger("ai.local_assistant")

STAFF_ROLES = {UserRole.STAFF, UserRole.WARDEN, UserRole.SUPER_ADMIN}
WARDEN_ROLES = {UserRole.WARDEN, UserRole.SUPER_ADMIN}

POLICY_SECTION_HINTS: dict[str, str] = {
    "policy_general": "1. General Hostel Regulations",
    "policy_entry_exit": "2. Hostel Entry and Exit Policy",
    "policy_leave": "3. Leave and Outstation Policy",
    "policy_room": "4. Room Allocation and Room Change Policy",
    "policy_fees": "5. Hostel Fee and Payment Policy",
    "policy_visitors": "6. Visitor Management Policy",
    "policy_mess": "7. Mess and Dining Policy",
    "policy_maintenance": "8. Maintenance and Complaint Management Policy",
    "policy_health_safety": "9. Health, Hygiene and Safety Policy",
    "policy_utilities": "10. Electricity, Water and Common Facilities",
    "policy_discipline": "11. Disciplinary Policy",
    "policy_vacating": "12. Vacating the Hostel and Clearance",
    "policy_amendments": "13. Policy Review and Amendments",
}

DAY_NAMES = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]

_DRAFT_NOTICE = (
    "Note: Cited from 'Kutumba Hostel Rules and Regulations 2026' (Draft handbook — "
    "pending institutional review; specific timings, charges, and procedures require official confirmation)."
)


def _extract_day_of_week(message: str) -> int | None:
    low = message.lower()
    now = datetime.now(ZoneInfo(get_settings().hostel_timezone))
    today_idx = (now.weekday() + 1) % 7
    if "today" in low or "tonight" in low:
        return today_idx
    if "tomorrow" in low:
        return (today_idx + 1) % 7
    for idx, name in enumerate(DAY_NAMES):
        if name.lower() in low:
            return idx
    return None


def _extract_student_query(message: str) -> str:
    code_match = re.search(r"\b([A-Za-z]{2,6}-\d{2,6}|\d{4,8})\b", message)
    if code_match:
        return code_match.group(1)
    cleaned = re.sub(
        r"^(please\s+)?(find|search|look\s+up|locate|check|show|get|which\s+room\s+(?:is|does)|what\s+block\s+is)\s+"
        r"(for\s+|the\s+|a\s+|student\s+|resident\s+|record\s+for\s+|profile\s+matching\s+|details\s+for\s+|directory\s+for\s+|named\s+)*",
        "",
        message.strip(),
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+(in\s+the\s+system|in|stay\s+in|assigned\s+to).*$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip(" ?.!\"'")


def _extract_complaint_text(message: str) -> str:
    if ":" in message:
        after = message.split(":", 1)[1].strip()
        if len(after) >= 4:
            return after
    cleaned = re.sub(
        r"^.*?\b(complaint\s+(?:be|about|for)|classify(?:\s+this\s+complaint)?|priority\s+(?:would\s+this\s+get|is\s+a\s+complaint\s+about|for)|category\s+(?:would\s+this\s+fall\s+under|is\s+this)|label\s+for|score\s+for)\b[:\-\s]*",
        "",
        message.strip(),
        flags=re.IGNORECASE,
    )
    return cleaned.strip(" ?.!\"'") or message.strip()


def _format_policy_passage(chunk: RetrievedChunk) -> str:
    lines = [ln.strip() for ln in chunk.text.strip().splitlines()]
    if lines and lines[0].startswith("#"):
        lines = lines[1:]
    body = "\n".join(lines).strip()
    if "---" in body:
        body = body.split("---", 1)[0].strip()
    return f"According to {chunk.source_label}:\n\n{body}\n\n{_DRAFT_NOTICE}"


def _chunk_to_citation(chunk: RetrievedChunk, index: int = 1) -> dict[str, Any]:
    first_rule = next(
        (ln.strip() for ln in chunk.text.splitlines() if ln.strip() and not ln.strip().startswith("#")),
        chunk.text[:160],
    )
    return {
        "tag": f"S{index}",
        "document_id": str(chunk.document_id),
        "document_title": chunk.document_title,
        "page_number": chunk.page_number,
        "section_path": chunk.section_path,
        "chunk_id": str(chunk.chunk_id),
        "quote": first_rule[:220],
    }


class LocalAssistantService:
    """Grounded, deterministic local assistant for Kutumba."""

    async def _run_tool(
        self,
        *,
        ctx: ToolContext,
        name: str,
        arguments: dict[str, Any] | None = None,
        executed: list[dict[str, Any]],
    ) -> dict[str, Any]:
        args = arguments or {}
        try:
            res = await registry.execute(name=name, arguments=args, ctx=ctx)
        except PermissionDeniedError as exc:
            executed.append({"name": name, "arguments": args, "ok": False})
            return {"error": "permission_denied", "message": exc.message}
        executed.append({"name": name, "arguments": args, "ok": "error" not in res})
        return res

    async def _retrieve_policy(
        self,
        *,
        session: AsyncSession,
        query: str,
        intent: str,
        top_k: int = 3,
    ) -> list[RetrievedChunk]:
        retrieval = RetrievalService(embedding_model="keyword")
        section_hint = POLICY_SECTION_HINTS.get(intent)
        search_query = f"{section_hint} {query}" if section_hint else query
        chunks = await retrieval.retrieve_lexical(session=session, query=search_query, top_k=top_k)
        if section_hint and chunks:
            exact = [c for c in chunks if c.section_path and section_hint.lower() in c.section_path.lower()]
            others = [c for c in chunks if c not in exact]
            chunks = exact + others
        return chunks

    async def respond(
        self,
        *,
        session: AsyncSession,
        principal: Principal,
        message: str,
    ) -> AssistantTurn:
        pred = predict_intent(message)
        intent = pred.intent
        ctx = ToolContext(session=session, principal=principal)
        executed: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []

        log.info("local_intent_routed", intent=intent, confidence=pred.confidence, role=principal.role.value)

        if intent == "greeting":
            return AssistantTurn(
                text="Namaste! I am the Kutumba Hostel Assistant. I can help you check your room, fees, leave status, complaints, mess menu, announcements, bed availability, or hostel policy rules.",
                iterations=1,
            )
        if intent == "thanks":
            return AssistantTurn(
                text="You're welcome! Let me know if you need help checking any hostel records or rules.",
                iterations=1,
            )
        if intent == "capabilities":
            staff_extra = (
                "\n- **Staff summaries:** Hostel occupancy, open/urgent complaints, pending leave requests, fee dues summary, and student lookup."
                if principal.role in STAFF_ROLES
                else ""
            )
            return AssistantTurn(
                text=(
                    "Here is what I can help you with using live Kutumba records and the hostel handbook:\n"
                    "- **Personal records (students):** Your profile, assigned room/bed, fee balance, leave status, and complaints.\n"
                    "- **General hostel info:** Today's or weekly mess menu, active announcements, free bed count, and available rooms/rates.\n"
                    "- **Hostel rules & policies:** Entry/exit timings, leave rules, fees, visitors, mess, maintenance, safety, utilities, discipline, and clearance.\n"
                    "- **Complaint helper:** Preview the predicted category and priority of a complaint description."
                    f"{staff_extra}\n\n"
                    "Note: Chat is read-only. To submit a complaint or leave request, please use the portal's Complaints or Leave pages."
                ),
                iterations=1,
            )
        if intent == "howto_complaint":
            return AssistantTurn(
                text=(
                    "Chat is read-only, so complaints cannot be submitted directly here.\n\n"
                    "**How to file a complaint in Kutumba:**\n"
                    "1. Open the **Complaints** page from the sidebar.\n"
                    "2. Describe the problem clearly (include your room/location and what is broken or unsafe).\n"
                    "3. Submit the form — Kutumba will automatically classify the category and priority for staff review."
                ),
                iterations=1,
            )
        if intent == "howto_leave":
            return AssistantTurn(
                text=(
                    "Chat is read-only, so leave applications cannot be submitted directly here.\n\n"
                    "**How to apply for leave in Kutumba:**\n"
                    "1. Open the **Leave** page from the sidebar.\n"
                    "2. Select the leave type, departure date, return date, and enter your reason.\n"
                    "3. Submit the request for hostel warden approval."
                ),
                iterations=1,
            )
        if intent == "private_other_student":
            return AssistantTurn(
                text="I cannot share another student's personal details, room assignment, leave requests, complaints, or fee balance. You can only view your own records.",
                iterations=1,
            )
        if intent in {"out_of_scope", "low_confidence"}:
            return AssistantTurn(
                text="I can only help with Kutumba hostel records, room availability, mess schedules, announcements, and hostel policy rules. Please ask a hostel-related question or check with the warden's office.",
                iterations=1,
            )
        if intent == "complaint_preview":
            sample_text = _extract_complaint_text(message)
            c_pred = predict_complaint(sample_text)
            review_note = "Flagged for urgent/human review." if c_pred.needs_human_review else "Standard review queue."
            return AssistantTurn(
                text=(
                    f"**Complaint Classification Preview** (not submitted)\n"
                    f"- **Text analyzed:** \"{sample_text}\"\n"
                    f"- **Predicted Category:** {c_pred.category} (confidence {c_pred.category_confidence:.0%})\n"
                    f"- **Predicted Priority:** {c_pred.priority} (confidence {c_pred.priority_confidence:.0%})\n"
                    f"- **Review Status:** {review_note}\n\n"
                    "To actually file this complaint, please submit it on the **Complaints** page."
                ),
                iterations=1,
            )

        if intent == "my_profile":
            data = await self._run_tool(ctx=ctx, name="get_student_profile", executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            return AssistantTurn(
                text=(
                    f"**Student Profile**\n"
                    f"- **Name:** {data['full_name']}\n"
                    f"- **Student Code:** {data['student_code']}\n"
                    f"- **College:** {data.get('college') or 'N/A'}\n"
                    f"- **Program:** {data.get('program') or 'N/A'}\n"
                    f"- **Status:** {data['status']}\n"
                    f"- **Admission Date:** {data.get('admission_date') or 'N/A'}"
                ),
                tool_calls=executed,
                iterations=1,
            )
        if intent == "my_room":
            data = await self._run_tool(ctx=ctx, name="get_room_assignment", executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            if not data.get("assigned"):
                return AssistantTurn(text="You do not currently have an active room or bed assignment.", tool_calls=executed, iterations=1)
            return AssistantTurn(
                text=(
                    f"**Your Room Assignment**\n"
                    f"- **Block:** {data['block']}\n"
                    f"- **Floor:** {data['floor']}\n"
                    f"- **Room Number:** {data['room_number']} ({data['room_type']})\n"
                    f"- **Bed:** {data['bed_label']}\n"
                    f"- **Assigned Since:** {data['since']}"
                ),
                tool_calls=executed,
                iterations=1,
            )
        if intent == "my_fees":
            data = await self._run_tool(ctx=ctx, name="get_fee_balance", executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            return AssistantTurn(
                text=(
                    f"**Your Hostel Fee Summary**\n"
                    f"- **Total Charged:** NPR {data['total_charged']}\n"
                    f"- **Total Paid:** NPR {data['total_paid']}\n"
                    f"- **Outstanding Balance:** NPR {data['outstanding_balance']}"
                ),
                tool_calls=executed,
                iterations=1,
            )
        if intent == "my_leave_status":
            data = await self._run_tool(ctx=ctx, name="get_leave_requests", executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            reqs = data.get("requests", [])
            if not reqs:
                return AssistantTurn(text="You have no leave requests on record.", tool_calls=executed, iterations=1)
            lines = [f"**Your Leave Requests ({len(reqs)}):**"]
            for r in reqs[:5]:
                lines.append(f"- **{r['type']}** ({r['from_date']} to {r['to_date']}): **{r['status']}** — {r['reason']}")
            return AssistantTurn(text="\n".join(lines), tool_calls=executed, iterations=1)
        if intent == "my_complaints":
            data = await self._run_tool(ctx=ctx, name="get_complaint_status", executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            items = data.get("complaints", [])
            if not items:
                return AssistantTurn(text="You have not submitted any complaints yet.", tool_calls=executed, iterations=1)
            lines = [f"**Your Complaints ({len(items)}):**"]
            for c in items[:5]:
                lines.append(f"- [{c['status']}] **{c.get('category') or 'UNCLASSIFIED'}** ({c.get('priority') or 'UNSET'}): {c.get('summary') or 'No summary'}")
            return AssistantTurn(text="\n".join(lines), tool_calls=executed, iterations=1)
        if intent == "mess_menu":
            dow = _extract_day_of_week(message)
            args = {"day_of_week": dow} if dow is not None else {}
            data = await self._run_tool(ctx=ctx, name="get_mess_information", arguments=args, executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            menu = data.get("menu", [])
            if not menu:
                label = DAY_NAMES[dow] if dow is not None else "this week"
                return AssistantTurn(text=f"No mess menu entries are currently posted for {label}.", tool_calls=executed, iterations=1)
            header = f"**Mess Menu ({DAY_NAMES[dow]}):**" if dow is not None else "**Weekly Mess Menu:**"
            lines = [header]
            for m in menu[:14]:
                time_str = f" ({m['serving_time']})" if m.get("serving_time") else ""
                lines.append(f"- **{DAY_NAMES[m['day_of_week']]} — {m['meal']}**{time_str}: {m['items']}")
            return AssistantTurn(text="\n".join(lines), tool_calls=executed, iterations=1)
        if intent == "announcements":
            data = await self._run_tool(ctx=ctx, name="search_announcements", executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            anns = data.get("announcements", [])
            if not anns:
                return AssistantTurn(text="There are no active announcements at the moment.", tool_calls=executed, iterations=1)
            lines = [f"**Active Hostel Announcements ({len(anns)}):**"]
            for a in anns[:5]:
                lines.append(f"- **{a['title']}**: {a['body']}")
            return AssistantTurn(text="\n".join(lines), tool_calls=executed, iterations=1)
        if intent == "free_beds":
            data = await self._run_tool(ctx=ctx, name="get_vacancy_summary", executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            by_type = ", ".join(f"{k}: {v}" for k, v in data.get("free_beds_by_room_type", {}).items()) or "None"
            return AssistantTurn(
                text=(
                    f"**Hostel Bed Availability**\n"
                    f"- **Vacant Beds Available:** {data['free_beds']}\n"
                    f"- **By Room Type:** {by_type}\n"
                    f"- **Reserved Beds:** {data['reserved_beds']}"
                ),
                tool_calls=executed,
                iterations=1,
            )
        if intent == "available_rooms":
            data = await self._run_tool(ctx=ctx, name="list_available_rooms", executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            rooms = data.get("rooms", [])
            if not rooms:
                return AssistantTurn(text="There are currently no vacant rooms available.", tool_calls=executed, iterations=1)
            lines = [f"**Available Rooms ({data['available_room_count']} total):**"]
            for r in rooms[:10]:
                lines.append(f"- **Block {r['block']}, Room {r['room_number']}** (Floor {r['floor']}, {r['room_type']}): {r['free_beds']} free bed(s) — NPR {r['monthly_rate_npr']}/month")
            return AssistantTurn(text="\n".join(lines), tool_calls=executed, iterations=1)

        if intent == "staff_occupancy":
            data = await self._run_tool(ctx=ctx, name="get_occupancy_summary", executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            return AssistantTurn(
                text=(
                    f"**Hostel Occupancy Summary**\n"
                    f"- **Total Beds:** {data['total_beds']}\n"
                    f"- **Occupied Beds:** {data['occupied_beds']}\n"
                    f"- **Vacant Beds:** {data['vacant_beds']}\n"
                    f"- **Occupancy Rate:** {data['occupancy_rate_percent']}%"
                ),
                tool_calls=executed,
                iterations=1,
            )
        if intent == "staff_complaints":
            data = await self._run_tool(ctx=ctx, name="get_complaint_summary", executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            pri_str = ", ".join(f"{k}: {v}" for k, v in data.get("open_by_priority", {}).items()) or "None"
            cat_str = ", ".join(f"{k}: {v}" for k, v in data.get("open_by_category", {}).items()) or "None"
            return AssistantTurn(
                text=(
                    f"**Hostel Complaint Summary**\n"
                    f"- **Total Complaints:** {data['total']}\n"
                    f"- **Open Complaints:** {data['open']} (Urgent: {data['open_urgent']})\n"
                    f"- **Open by Priority:** {pri_str}\n"
                    f"- **Open by Category:** {cat_str}"
                ),
                tool_calls=executed,
                iterations=1,
            )
        if intent == "staff_pending_leave":
            data = await self._run_tool(ctx=ctx, name="list_pending_leave", executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            reqs = data.get("requests", [])
            if not reqs:
                return AssistantTurn(text="There are no pending leave requests waiting for approval.", tool_calls=executed, iterations=1)
            lines = [f"**Pending Leave Requests ({data['pending_total']} total):**"]
            for r in reqs[:10]:
                lines.append(f"- **{r['student_name']} ({r['student_code']})** — {r['type']} ({r['from_date']} to {r['to_date']}): {r['reason']}")
            return AssistantTurn(text="\n".join(lines), tool_calls=executed, iterations=1)
        if intent == "staff_dues_summary":
            data = await self._run_tool(ctx=ctx, name="get_dues_summary", executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            return AssistantTurn(
                text=(
                    f"**Hostel Fee Dues Summary**\n"
                    f"- **Students with Outstanding Dues:** {data['students_with_dues']}\n"
                    f"- **Total Outstanding Balance:** NPR {data['total_outstanding']}"
                ),
                tool_calls=executed,
                iterations=1,
            )
        if intent == "staff_find_student":
            if principal.role not in WARDEN_ROLES:
                return AssistantTurn(text="Only wardens and super administrators can look up student records.", iterations=1)
            search_term = _extract_student_query(message)
            if len(search_term) < 2:
                return AssistantTurn(text="Please provide at least two characters of the student's name or student code.", iterations=1)
            data = await self._run_tool(ctx=ctx, name="find_student", arguments={"query": search_term}, executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            students = data.get("students", [])
            if not students:
                return AssistantTurn(text=f"No student found matching '{search_term}'.", tool_calls=executed, iterations=1)
            lines = [f"**Matching Students ({data['count']}):**"]
            for s in students:
                loc = f"Block {s['block']}, Room {s['room_number']}" if s.get("room_number") else "Unassigned"
                lines.append(f"- **{s['full_name']} ({s['student_code']})** — Status: {s['status']}, College: {s.get('college') or 'N/A'}, Room: {loc}")
            return AssistantTurn(text="\n".join(lines), tool_calls=executed, iterations=1)
        if intent.startswith("policy_"):
            chunks = await self._retrieve_policy(session=session, query=message, intent=intent, top_k=2)
            executed.append({"name": "search_hostel_documents", "arguments": {"query": message}, "ok": bool(chunks)})
            if not chunks:
                return AssistantTurn(
                    text="I could not find a matching section in the uploaded hostel handbook. Please check with the warden's office for official confirmation.",
                    tool_calls=executed,
                    iterations=1,
                )
            top = chunks[0]
            citations.append(_chunk_to_citation(top, 1))
            return AssistantTurn(text=_format_policy_passage(top), tool_calls=executed, citations=citations, iterations=1)

        return AssistantTurn(
            text="I'm not sure how to answer that. You can ask about your room, fees, leave, complaints, mess menu, bed availability, or hostel policy rules.",
            iterations=1,
        )

    async def answer_documents(self, *, session: AsyncSession, question: str, top_k: int = 5) -> RagAnswer:
        pred = predict_intent(question)
        intent = pred.intent if pred.intent.startswith("policy_") else ""
        chunks = await self._retrieve_policy(session=session, query=question, intent=intent, top_k=top_k)
        if not chunks:
            return RagAnswer(
                answer="I could not find anything covering that question in the uploaded hostel documents. Please check with the warden's office rather than relying on assumptions.",
                grounded=False,
                citations=[],
                chunks=[],
            )
        top = chunks[0]
        citations = [_chunk_to_citation(c, idx) for idx, c in enumerate(chunks[:2], start=1)]
        return RagAnswer(answer=_format_policy_passage(top), grounded=True, citations=citations, chunks=chunks)
