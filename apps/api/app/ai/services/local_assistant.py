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


def _fmt_block(block_name: str | None) -> str:
    b = (block_name or "").strip()
    if not b:
        return "Unknown Block"
    m = re.match(r"^(?:block\s+)?([a-z0-9-]+)(?:\s+block)?$", b, re.IGNORECASE)
    if m:
        code = m.group(1).upper() if len(m.group(1)) <= 2 else m.group(1)
        return f"Block {code}"
    return b if "block" in b.lower() else f"Block {b}"


def _extract_block_filter(message: str) -> str | None:
    m = re.search(r"\bblock\s+([a-z0-9-]+)\b", message, re.IGNORECASE)
    if not m:
        m = re.search(r"\b(?!in\b|the\b|for\b|of\b|at\b|from\b|a\b)([a-z0-9-]+)\s+block\b", message, re.IGNORECASE)
    if m:
        token = m.group(1)
        return f"{token.upper()} Block" if len(token) == 1 else token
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
    cleaned = re.sub(r"\b(?:email|e-mail|phone|contact|room|profile|details|info|information|record|records|status)\b", "", cleaned, flags=re.IGNORECASE).strip(" ?.,:\'\"")
    return cleaned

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




def _refine_student_live_intent(message: str, intent: str) -> str:
    """Narrow fallback ONLY when classifier returns low_confidence."""
    if intent != "low_confidence":
        return intent

    q = message.strip().lower()
    if re.search(
        r"\b(policy|policies|rule|rules|regulation|allowed|prohibited|penalty|fine|refund|curfew|night|9\s*pm|after|timing|without\s+approval|leave\s+the\s+hostel|can\s+i\s+leave|may\s+i\s+leave|how\s+(?:can|do|to)|where\s+(?:can|do)|when\s+should\s+i\s+return|be\s+back)\b",
        q,
    ):
        return intent

    if re.search(r"\b(my|i|am\s+i|have\s+i|do\s+i|did\s+i)\b", q):
        if re.search(r"\b(profile|student\s+id|email|phone|course|program|registration)\b", q):
            return "my_profile"
        if re.search(r"\b(room|roommate|block|bed\s+number|allocation|accommodation)\b", q):
            return "my_room"
        if re.search(r"\b(fee|fees|owe|paid|payment|balance|due|unpaid)\b", q):
            return "my_fees"
        if re.search(r"\b(my\s+leave|approved\s+leave|leave\s+request|leave\s+requests|leave\s+status|leave\s+history|leave\s+been\s+approved|leave\s+rejected|pending\s+leave)\b", q):
            return "my_leave_status"
        if re.search(r"\b(complaint|complaints|resolved|processed|closed)\b", q):
            return "my_complaints"

    if re.search(r"\b(notification|notifications|announcement|announcements|notice|notices)\b", q):
        return "announcements"
    if re.search(r"\b(vacancy\s+summary|vacant\s+bed|free\s+bed)\b", q):
        return "free_beds"
    if re.search(r"\b(room\s+availability|vacant\s+room|available\s+room|empty\s+room)\b", q):
        return "available_rooms"
    return intent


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
        intent = _refine_student_live_intent(message, pred.intent)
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
        is_howto_complaint_q = bool(
            re.search(
                r"\b(how\s+(?:can|do|to|should)\s+i|where\s+(?:can|do)\s+i|steps\s+to)\s+(?:file|submit|lodge|raise|make|register|report|complain)\b",
                message,
                re.IGNORECASE,
            )
            and re.search(r"\b(complain|complaint|issue|problem|report|food|mess|wifi|water|room|clean|hygiene|maintenance)\b", message, re.IGNORECASE)
        )
        if intent == "howto_complaint" or is_howto_complaint_q:
            return AssistantTurn(
                text=(
                    "Chat is read-only, so complaints cannot be submitted directly here.\n\n"
                    "**How to file a complaint in Kutumba:**\n"
                    "1. Open the **Complaints** page from the sidebar.\n"
                    "2. Click **New Complaint**, enter a clear title and description of the issue (for example, food quality, mess hygiene, Wi-Fi, or room maintenance).\n"
                    "3. Submit the form — Kutumba will automatically classify the category (such as Mess/Food or Maintenance) and priority for staff review."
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
            if principal.role not in WARDEN_ROLES:
                return AssistantTurn(
                    text="I cannot share another student's personal details, room assignment, leave requests, complaints, or fee balance. You can only view your own records.",
                    iterations=1,
                )
            lower_msg = message.lower()
            room_type_arg = ""
            if re.search(r"\bsingle\s+room\b", lower_msg):
                room_type_arg = "SINGLE"
            elif re.search(r"\bdouble\s+room\b", lower_msg):
                room_type_arg = "DOUBLE"
            elif re.search(r"\btriple\s+room\b", lower_msg):
                room_type_arg = "TRIPLE"

            m_room_num = re.search(r"\broom\s+([a-z0-9-]+)\b", lower_msg)
            room_num_arg = m_room_num.group(1) if m_room_num and m_room_num.group(1) not in {"number", "type"} else ""

            block_arg = ""
            m_blk = re.search(r"\bblock\s+([a-z0-9-]+)\b", message, re.IGNORECASE)
            if m_blk and m_blk.group(1).lower() not in {"is", "are", "of", "the"}:
                block_arg = m_blk.group(1)

            is_roommate_overview = bool(re.search(r"\b(?:who\s+(?:have|has|are)\s+roommat\w*|all\s+roommat\w*|roommat\w*\s+list)\b", lower_msg))
            is_sharing_rooms_query = bool(re.search(r"\b(?:which\s+students?\s+(?:are\s+)?sharing\s+rooms?|sharing\s+rooms?)\b", lower_msg))
            is_single_occupant_room_query = bool(re.search(r"\b(?:which\s+rooms?\s+have\s+(?:only\s+)?(?:one|1)\s+occupant(?:s)?|only\s+(?:one|1)\s+occupant)\b", lower_msg))
            is_name_list_query = bool(re.search(r"\bname(?:s)?\s+of\s+(?:all\s+)?students\b", lower_msg))
            is_room_or_block_query = bool(
                room_type_arg
                or room_num_arg
                or block_arg
                or re.search(r"\b(?:staying|lives?|which\s+block|which\s+room)\b", lower_msg)
            )
            is_roster = bool(
                re.search(
                    r"\b(all\s+students|list\b.*\bstudents|names\s+of\s+students|student\s+beds|bed\s+assignments)\b",
                    lower_msg,
                )
            ) or is_roommate_overview or is_sharing_rooms_query or is_single_occupant_room_query or is_name_list_query or is_room_or_block_query
            target_name = ""
            if not is_roster:
                m_of = re.search(r"\b(?:roommate(?:s)?\s+of|details\s+of|info\s+on|about|for)\s+([a-zA-Z][a-zA-Z .'-]{1,50})", message, re.IGNORECASE)
                if m_of:
                    target_name = re.sub(r"[?.!,]+$", "", m_of.group(1)).strip()
                else:
                    cleaned_q = _extract_student_query(message)
                    cleaned_q = re.sub(r"\b(?:who|is|are|the|roommate|roommates|roommated|bed|room|block|single|staying|of|for|what|which|have|has)\b", "", cleaned_q, flags=re.IGNORECASE).strip(" ?.,")
                    if len(cleaned_q) >= 2:
                        target_name = cleaned_q

            args: dict[str, Any] = {}
            if target_name:
                args["query"] = target_name
            if room_type_arg:
                args["room_type"] = room_type_arg
            if block_arg:
                args["block"] = block_arg
            if room_num_arg:
                args["room_number"] = room_num_arg
            data = await self._run_tool(ctx=ctx, name="list_student_bed_assignments", arguments=args, executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            students = data.get("students", [])
            if is_sharing_rooms_query and students:
                students = [s for s in students if s.get("roommates")]
            elif is_single_occupant_room_query and students:
                room_counts: dict[tuple[Any, Any], int] = {}
                for s in students:
                    if s.get("room_number") is not None:
                        key = (s.get("block"), s.get("room_number"))
                        room_counts[key] = room_counts.get(key, 0) + 1
                students = [
                    s for s in students
                    if s.get("room_number") is not None and room_counts.get((s.get("block"), s.get("room_number"))) == 1
                ]
            if not students:
                msg = f"No student found matching '{target_name}'." if target_name else "No student records found."
                return AssistantTurn(text=msg, tool_calls=executed, iterations=1)

            if target_name:
                lines = [f"**Student Record & Roommate Details ({len(students)}):**"]
                for s in students:
                    loc = f"{_fmt_block(s['block'])}, Room {s['room_number']} (Bed {s['bed_label']})" if s.get("room_number") else "Unassigned"
                    mates = ", ".join(s["roommates"]) if s.get("roommates") else "None (no active roommate)"
                    email_part = f", Email: {s['email']}" if s.get("email") else ""
                    lines.append(f"- **{s['full_name']} ({s['student_code']})** — Room: {loc}, Roommate(s): {mates}{email_part}, Status: {s['status']}")
                return AssistantTurn(text="\n".join(lines), tool_calls=executed, iterations=1)

            if is_roommate_overview:
                paired = [s for s in students if s.get("roommates")]
                if not paired:
                    return AssistantTurn(text="No active roommates found in current bed assignments.", tool_calls=executed, iterations=1)
                lines = [f"**Students With Active Roommates ({len(paired)}):**"]
                for s in paired:
                    loc = f"{_fmt_block(s['block'])}, Room {s['room_number']} (Bed {s['bed_label']})" if s.get("room_number") else "Unassigned"
                    mates = ", ".join(s["roommates"])
                    lines.append(f"- **{s['full_name']} ({s['student_code']})** — {loc} | Roommate(s): {mates}")
                return AssistantTurn(text="\n".join(lines), tool_calls=executed, iterations=1)

            lines = [f"**Student Bed Assignments ({data['count']} total):**"]
            for s in students:
                loc = f"{_fmt_block(s['block'])}, Room {s['room_number']} (Bed {s['bed_label']})" if s.get("room_number") else "Unassigned"
                mates = ", ".join(s["roommates"]) if s.get("roommates") else "None"
                lines.append(f"- **{s['full_name']} ({s['student_code']})** — {loc} | Roommate(s): {mates}")
            return AssistantTurn(text="\n".join(lines), tool_calls=executed, iterations=1)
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
                    f"- **Email:** {data.get('email') or 'Not on record'}\n"
                    f"- **Phone:** {data.get('phone') or 'Not on record'}\n"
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
            mates = ", ".join(data.get("roommates") or []) or "None (no active roommate)"
            return AssistantTurn(
                text=(
                    f"**Your Room Assignment**\n"
                    f"- **Block:** {data['block']}\n"
                    f"- **Floor:** {data['floor']}\n"
                    f"- **Room Number:** {data['room_number']} ({data['room_type']})\n"
                    f"- **Bed:** {data['bed_label']}\n"
                    f"- **Roommate(s):** {mates}\n"
                    f"- **Assigned Since:** {data['since']}"
                ),
                tool_calls=executed,
                iterations=1,
            )
        if intent == "my_fees":
            data = await self._run_tool(ctx=ctx, name="get_fee_balance", executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            lines = [
                "**Your Hostel Fee Summary**",
                f"- **Total Charged:** NPR {data['total_charged']}",
                f"- **Total Paid:** NPR {data['total_paid']}",
                f"- **Outstanding Balance:** NPR {data['outstanding_balance']}",
                "- **Scheduled Due Date:** Not stored on your ledger record (check official fee notices or the Fees page).",
            ]
            entries = data.get("recent_entries") or []
            if entries:
                lines.append("- **Recent Ledger Activity:**")
                for e in entries[:5]:
                    desc = f" ({e['description']})" if e.get("description") else ""
                    date_str = f"{e['date']}: " if e.get("date") else ""
                    lines.append(f"  - {date_str}{e['type']} — NPR {e['amount_npr']}{desc}")
            else:
                lines.append("- **Recent Ledger Activity:** No ledger entries recorded yet.")
            return AssistantTurn(text="\n".join(lines), tool_calls=executed, iterations=1)
        if intent == "my_leave_status":
            data = await self._run_tool(ctx=ctx, name="get_leave_requests", executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            reqs = data.get("leave_requests") or data.get("requests") or []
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
            block_filter = _extract_block_filter(message)
            args = {"block": block_filter} if block_filter else {}
            data = await self._run_tool(ctx=ctx, name="list_available_rooms", arguments=args, executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            rooms = data.get("rooms", [])
            if not rooms:
                suffix = f" in {block_filter}" if block_filter else ""
                return AssistantTurn(text=f"There are currently no vacant rooms available{suffix}.", tool_calls=executed, iterations=1)
            total = data.get("count", len(rooms))
            lines = [f"**Available Rooms ({total} total):**"]
            for r in rooms[:10]:
                lines.append(f"- **{_fmt_block(r['block'])}, Room {r['room_number']}** (Floor {r['floor']}, {r['room_type']}): {r['free_beds']} free bed(s) — NPR {r['monthly_rate_npr']}/month")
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
            if len(search_term) < 2 or search_term.lower() in {"email", "details", "info", "information", "record", "records", "profile"}:
                return AssistantTurn(text="Please specify the student's name or student code (e.g., 'Find student Sita' or 'Find student KH-2026-001').", iterations=1)
            data = await self._run_tool(ctx=ctx, name="find_student", arguments={"query": search_term}, executed=executed)
            if "error" in data:
                return AssistantTurn(text=data["message"], tool_calls=executed, iterations=1)
            students = data.get("students", [])
            if not students:
                return AssistantTurn(text=f"No student found matching '{search_term}'.", tool_calls=executed, iterations=1)
            lines = [f"**Matching Students ({data['count']}):**"]
            for s in students:
                loc = f"{_fmt_block(s['block'])}, Room {s['room_number']}" if s.get("room_number") else "Unassigned"
                email_part = f", Email: {s['email']}" if s.get("email") else ""
                lines.append(f"- **{s['full_name']} ({s['student_code']})** — Status: {s['status']}{email_part}, College: {s.get('college') or 'N/A'}, Room: {loc}")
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
