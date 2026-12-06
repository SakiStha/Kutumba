


"""Add medical, billing, room and leave complaint categories.

Revision ID: 0005_complaint_categories
Revises: 0004_notifications_billing
"""

from alembic import op

revision = "0005_complaint_categories"
down_revision = "0004_notifications_billing"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for value in ("MEDICAL", "FEES_BILLING", "ROOM_ALLOCATION", "LEAVE_ATTENDANCE"):
        op.execute(f"ALTER TYPE complaint_category ADD VALUE IF NOT EXISTS '{value}' BEFORE 'OTHER'")


def downgrade() -> None:
    # PostgreSQL cannot drop a value from an enum type; the extra values stay.
    pass
