"""Read-only check: run the assistant's tools as a chosen user.

Run from apps/api:

    .venv/bin/python scripts/check_tools.py --email someone@example.com
    .venv/bin/python scripts/check_tools.py --email warden@example.com \
        --tool find_student --args '{"query": "ram"}'

It builds the same Principal the API builds (user id, role, student id), calls the
tools through the registry (so role checks apply), prints the results and then
rolls back. It never calls write tools and never commits.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

# Make `import app...` work when this file is run as scripts/check_tools.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Tools that need an argument or call the document search; only run on request.
NEEDS_ARGS = {"find_student", "search_hostel_documents"}


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--email", required=True, help="Account to act as.")
    parser.add_argument("--tool", help="Run only this tool.")
    parser.add_argument("--args", default="{}", help="JSON arguments for --tool.")
    opts = parser.parse_args()

    from sqlalchemy import select

    import app.ai.tools.hostel_tools  # noqa: F401  (registers the tools)
    import app.ai.tools.staff_tools  # noqa: F401  (registers the tools)
    from app.ai.tools.registry import Principal, ToolContext, registry
    from app.core.db import get_session
    from app.core.errors import PermissionDeniedError
    from app.models.user import Student, User

    names = registry.all_names()
    print(f"Registered tools ({len(names)}): {', '.join(names) or 'NONE'}")
    if not names:
        print("ERROR: the registry is empty.")
        return 1

    agen = get_session()
    session = await agen.__anext__()
    try:
        try:
            email_column = User.email
        except AttributeError:
            print("ERROR: the User model has no 'email' column; tell Claude its login field.")
            return 1

        user = (await session.execute(select(User).where(email_column == opts.email))).scalar_one_or_none()
        if user is None:
            print(f"ERROR: no user with email {opts.email}")
            return 1
        student_id = (
            await session.execute(select(Student.id).where(Student.user_id == user.id))
        ).scalar_one_or_none()
        principal = Principal(user_id=user.id, role=user.role, student_id=student_id)
        print(f"Acting as role={user.role.value}, has_student_record={student_id is not None}\n")
        ctx = ToolContext(session=session, principal=principal)

        if opts.tool:
            wanted = [opts.tool]
            arguments = json.loads(opts.args)
        else:
            wanted = names
            arguments = {}

        for name in wanted:
            tool = registry.get(name)
            if tool is None:
                print(f"== {name}: unknown tool")
                continue
            if tool.is_write:
                print(f"== {name}: write tool, skipped")
                continue
            if not opts.tool and name in NEEDS_ARGS:
                print(f"== {name}: needs arguments, skipped (use --tool {name} --args '...')")
                continue
            if principal.role not in tool.allowed_roles:
                print(f"== {name}: not allowed for this role (expected for role checks)")
                continue
            try:
                result = await registry.execute(name=name, arguments=arguments, ctx=ctx)
            except PermissionDeniedError as exc:
                print(f"== {name}: DENIED ({exc.message})")
                continue
            print(f"== {name}")
            print(json.dumps(result, indent=2, default=str))
    finally:
        await session.rollback()
        await session.close()
        await agen.aclose()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
