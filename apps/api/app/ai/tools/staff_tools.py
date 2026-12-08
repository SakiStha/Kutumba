"""Additional read-only backend tools for the hostel assistant.

Same rules as hostel_tools.py:
  * every figure comes from PostgreSQL, never from a model;
  * no tool accepts an identity argument;
  * roles are declared per tool and re-checked by the registry on every call.

Nothing here writes to the database.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import and_, case, exists, func, or_, select

from app.ai.tools.registry import ToolContext, registry
from app.models.complaint import Complaint
from app.models.enums import (
    AssignmentStatus,
    BedStatus,
    ComplaintPriority,
    ComplaintStatus,
    LeaveStatus,
    LedgerEntryType,
    RoomStatus,
    RoomType,
    UserRole,
)
from app.models.finance import StudentLedgerEntry
from app.models.hostel import Bed, BedAssignment, Block, Room
from app.models.leave import LeaveRequest
from app.models.user import Student, User

ALL_ROLES = {UserRole.STUDENT, UserRole.STAFF, UserRole.WARDEN, UserRole.SUPER_ADMIN}
STAFF_ROLES = {UserRole.STAFF, UserRole.WARDEN, UserRole.SUPER_ADMIN}
# Same people who may see student names on the complaints page.
NAME_VIEWERS = {UserRole.WARDEN, UserRole.SUPER_ADMIN}

OPEN_COMPLAINT_STATUSES = (
    ComplaintStatus.SUBMITTED,
    ComplaintStatus.TRIAGED,
    ComplaintStatus.IN_PROGRESS,
)


def _free_bed_conditions() -> tuple[Any, ...]:
    """A bed is free only if the bed is VACANT, its room is AVAILABLE and it has
    no ACTIVE assignment. RESERVED and OUT_OF_SERVICE beds are not free."""
    occupied = exists().where(
        BedAssignment.bed_id == Bed.id, BedAssignment.status == AssignmentStatus.ACTIVE
    )
    return (
        Bed.status == BedStatus.VACANT,
        Room.status == RoomStatus.AVAILABLE,
        ~occupied,
    )


def _key(value: Any) -> str:
    return value.value if value is not None else "UNSET"


# --------------------------------------------------------------------------
# Rooms and beds (everyone; no resident information)
# --------------------------------------------------------------------------


@registry.register(
    name="get_vacancy_summary",
    description=(
        "Count the beds that are free right now, in total and by room type. "
        "Also reports reserved and out-of-service beds. No resident data."
    ),
    allowed_roles=ALL_ROLES,
)
async def get_vacancy_summary(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    rows = (
        await ctx.session.execute(
            select(Room.room_type, func.count(Bed.id))
            .select_from(Bed)
            .join(Room, Room.id == Bed.room_id)
            .where(*_free_bed_conditions())
            .group_by(Room.room_type)
        )
    ).all()
    by_type = {room_type.value: int(count) for room_type, count in rows}

    held = (
        await ctx.session.execute(
            select(Bed.status, func.count(Bed.id))
            .where(Bed.status.in_([BedStatus.RESERVED, BedStatus.OUT_OF_SERVICE]))
            .group_by(Bed.status)
        )
    ).all()
    held_by_status = {status.value: int(count) for status, count in held}

    return {
        "free_beds": sum(by_type.values()),
        "free_beds_by_room_type": by_type,
        "reserved_beds": held_by_status.get(BedStatus.RESERVED.value, 0),
        "out_of_service_beds": held_by_status.get(BedStatus.OUT_OF_SERVICE.value, 0),
        "as_of": datetime.now(UTC).isoformat(),
    }


@registry.register(
    name="list_available_rooms",
    description=(
        "List rooms that currently have at least one free bed, with block, floor, "
        "room number, room type, number of free beds and monthly rate in NPR. "
        "Optional filters. No resident data."
    ),
    parameters={
        "type": "object",
        "properties": {
            "room_type": {
                "type": "string",
                "enum": [t.value for t in RoomType],
                "description": "Optional room type filter.",
            },
            "block": {"type": "string", "description": "Optional block name filter."},
            "floor": {"type": "integer", "description": "Optional floor number filter."},
        },
    },
    allowed_roles=ALL_ROLES,
)
async def list_available_rooms(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    limit = 20
    conditions = list(_free_bed_conditions())

    if room_type := args.get("room_type"):
        try:
            conditions.append(Room.room_type == RoomType(room_type))
        except ValueError:
            return {"error": "bad_argument", "message": f"Unknown room type: {room_type}"}
    if block := args.get("block"):
        conditions.append(func.lower(Block.name).contains(str(block).lower(), autoescape=True))
    floor = args.get("floor")
    if floor is not None:
        if not isinstance(floor, int) or isinstance(floor, bool) or floor < 0:
            return {"error": "bad_argument", "message": "floor must be a non-negative integer."}
        conditions.append(Room.floor == floor)

    rows = (
        await ctx.session.execute(
            select(
                Block.name,
                Room.floor,
                Room.room_number,
                Room.room_type,
                Room.monthly_rate_npr,
                func.count(Bed.id).label("free_beds"),
            )
            .select_from(Bed)
            .join(Room, Room.id == Bed.room_id)
            .join(Block, Block.id == Room.block_id)
            .where(*conditions)
            .group_by(
                Block.name,
                Room.id,
                Room.floor,
                Room.room_number,
                Room.room_type,
                Room.monthly_rate_npr,
            )
            .order_by(Block.name, Room.floor, Room.room_number)
            .limit(limit + 1)
        )
    ).all()

    shown = rows[:limit]
    return {
        "count": len(shown),
        "truncated": len(rows) > limit,
        "rooms": [
            {
                "block": r[0],
                "floor": r[1],
                "room_number": r[2],
                "room_type": r[3].value,
                "monthly_rate_npr": r[4],
                "free_beds": int(r[5]),
            }
            for r in shown
        ],
    }


# --------------------------------------------------------------------------
# Staff-only summaries
# --------------------------------------------------------------------------


@registry.register(
    name="get_complaint_summary",
    description=(
        "Hostel-wide complaint counts: all complaints by status, and open complaints "
        "(submitted, triaged, in progress) by priority and by category. Staff only."
    ),
    allowed_roles=STAFF_ROLES,
)
async def get_complaint_summary(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    session = ctx.session
    by_status = (
        await session.execute(
            select(Complaint.status, func.count(Complaint.id)).group_by(Complaint.status)
        )
    ).all()
    open_by_priority = (
        await session.execute(
            select(Complaint.priority, func.count(Complaint.id))
            .where(Complaint.status.in_(OPEN_COMPLAINT_STATUSES))
            .group_by(Complaint.priority)
        )
    ).all()
    open_by_category = (
        await session.execute(
            select(Complaint.category, func.count(Complaint.id))
            .where(Complaint.status.in_(OPEN_COMPLAINT_STATUSES))
            .group_by(Complaint.category)
        )
    ).all()

    status_counts = {_key(s): int(n) for s, n in by_status}
    priority_counts = {_key(p): int(n) for p, n in open_by_priority}
    return {
        "total": sum(status_counts.values()),
        "open": sum(priority_counts.values()),
        "by_status": status_counts,
        "open_by_priority": priority_counts,
        "open_urgent": priority_counts.get(ComplaintPriority.URGENT.value, 0),
        "open_by_category": {_key(c): int(n) for c, n in open_by_category},
        "as_of": datetime.now(UTC).isoformat(),
    }


@registry.register(
    name="list_pending_leave",
    description=(
        "List leave requests waiting for approval (oldest start date first), with "
        "the student's name and code. Wardens and administrators only."
    ),
    allowed_roles=NAME_VIEWERS,
)
async def list_pending_leave(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    total = (
        await ctx.session.execute(
            select(func.count(LeaveRequest.id)).where(LeaveRequest.status == LeaveStatus.PENDING)
        )
    ).scalar_one()
    rows = (
        await ctx.session.execute(
            select(LeaveRequest, Student.student_code, User.full_name)
            .join(Student, Student.id == LeaveRequest.student_id)
            .join(User, User.id == Student.user_id)
            .where(LeaveRequest.status == LeaveStatus.PENDING)
            .order_by(LeaveRequest.from_date)
            .limit(10)
        )
    ).all()
    return {
        "pending_total": int(total),
        "shown": len(rows),
        "requests": [
            {
                "student_name": name,
                "student_code": code,
                "type": leave.leave_type.value,
                "from_date": leave.from_date.isoformat(),
                "to_date": leave.to_date.isoformat(),
                "reason": leave.reason,
            }
            for leave, code, name in rows
        ],
    }


@registry.register(
    name="get_dues_summary",
    description=(
        "How many students currently owe fees and the total outstanding amount in NPR, "
        "computed from the ledger. No student names. Wardens and administrators only."
    ),
    allowed_roles=NAME_VIEWERS,
)
async def get_dues_summary(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    signed = case(
        (StudentLedgerEntry.entry_type == LedgerEntryType.DEBIT, StudentLedgerEntry.amount_npr),
        (StudentLedgerEntry.entry_type == LedgerEntryType.CREDIT, -StudentLedgerEntry.amount_npr),
        else_=0,
    )
    per_student = (
        select(
            StudentLedgerEntry.student_id.label("student_id"),
            func.sum(signed).label("balance"),
        )
        .group_by(StudentLedgerEntry.student_id)
        .subquery()
    )
    row = (
        await ctx.session.execute(
            select(func.count(), func.coalesce(func.sum(per_student.c.balance), 0))
            .select_from(per_student)
            .where(per_student.c.balance > 0)
        )
    ).one()
    return {
        "currency": "NPR",
        "students_with_dues": int(row[0]),
        "total_outstanding": str(row[1]),
        "as_of": datetime.now(UTC).isoformat(),
    }


@registry.register(
    name="find_student",
    description=(
        "Find students by part of their name or student code. Returns name, code, "
        "status, college and current room. Wardens and administrators only."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Part of a name or student code."}
        },
        "required": ["query"],
    },
    allowed_roles=NAME_VIEWERS,
)
async def find_student(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    query = str(args.get("query") or "").strip().lower()
    if len(query) < 2:
        return {"error": "bad_argument", "message": "Give at least two characters."}

    limit = 5
    rows = (
        await ctx.session.execute(
            select(
                Student.student_code,
                User.full_name,
                User.email,
                Student.status,
                Student.college,
                Block.name,
                Room.room_number,
            )
            .select_from(Student)
            .join(User, User.id == Student.user_id)
            .outerjoin(
                BedAssignment,
                and_(
                    BedAssignment.student_id == Student.id,
                    BedAssignment.status == AssignmentStatus.ACTIVE,
                ),
            )
            .outerjoin(Bed, Bed.id == BedAssignment.bed_id)
            .outerjoin(Room, Room.id == Bed.room_id)
            .outerjoin(Block, Block.id == Room.block_id)
            .where(
                or_(
                    func.lower(User.full_name).contains(query, autoescape=True),
                    func.lower(Student.student_code).contains(query, autoescape=True),
                )
            )
            .order_by(User.full_name)
            .limit(limit + 1)
        )
    ).all()

    shown = rows[:limit]
    return {
        "count": len(shown),
        "truncated": len(rows) > limit,
        "students": [
            {
                "student_code": r[0],
                "full_name": r[1],
                "email": r[2],
                "status": r[3].value,
                "college": r[4],
                "block": r[5],
                "room_number": r[6],
            }
            for r in shown
        ],
    }


@registry.register(
    name="list_student_bed_assignments",
    description=(
        "List students along with their assigned block, room number, bed label, and roommates. "
        "Restricted to warden and super_admin."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Optional student name or code filter."},
            "room_type": {"type": "string", "description": "Optional room type filter (SINGLE, DOUBLE, TRIPLE)."},
            "block": {"type": "string", "description": "Optional block name filter."},
            "room_number": {"type": "string", "description": "Optional room number filter."},
        },
    },
    allowed_roles=ALL_ROLES,
)
async def list_student_bed_assignments(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    role_val = str(getattr(ctx.principal.role, "value", ctx.principal.role)).strip().lower()
    if ctx.principal.role not in NAME_VIEWERS and role_val not in {"warden", "super_admin"}:
        return {"error": "forbidden", "message": "Only hostel staff can view student bed assignments."}
    query = str(args.get("query") or "").strip().lower()
    room_type_filter = str(args.get("room_type") or "").strip().upper()
    block_filter = str(args.get("block") or "").strip().lower()
    room_number_filter = str(args.get("room_number") or "").strip().lower()
    stmt = (
        select(
            Student.id,
            Student.student_code,
            User.full_name,
            User.email,
            Student.status,
            Block.name,
            Room.id,
            Room.room_number,
            Bed.bed_label,
            Room.room_type,
        )
        .select_from(Student)
        .join(User, User.id == Student.user_id)
        .outerjoin(
            BedAssignment,
            and_(
                BedAssignment.student_id == Student.id,
                BedAssignment.status == AssignmentStatus.ACTIVE,
            ),
        )
        .outerjoin(Bed, Bed.id == BedAssignment.bed_id)
        .outerjoin(Room, Room.id == Bed.room_id)
        .outerjoin(Block, Block.id == Room.block_id)
        .order_by(User.full_name)
    )
    rows = (await ctx.session.execute(stmt)).all()

    by_room: dict[Any, list[str]] = {}
    for r in rows:
        if r[6] is not None:
            by_room.setdefault(r[6], []).append(f"{r[2]} ({r[1]})")

    results = []
    for r in rows:
        r_type_val = r[9].value.upper() if r[9] is not None else ""
        r_block_val = (r[5] or "").lower()
        r_room_val = str(r[7] or "").lower()
        if query and query not in r[2].lower() and query not in r[1].lower():
            continue
        if room_type_filter and r_type_val != room_type_filter:
            continue
        if block_filter and block_filter not in r_block_val:
            continue
        if room_number_filter and r_room_val != room_number_filter:
            continue
        roommates = [name for name in by_room.get(r[6], []) if name != f"{r[2]} ({r[1]})"]
        results.append(
            {
                "student_code": r[1],
                "full_name": r[2],
                "email": r[3],
                "status": r[4].value,
                "block": r[5],
                "room_number": r[7],
                "bed_label": r[8],
                "room_type": r_type_val or None,
                "roommates": roommates,
            }
        )

    return {
        "count": len(results),
        "students": results[:50],
    }
