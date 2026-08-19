"""add encounter logs, markings, profile code, and health snapshot

Revision ID: 004_logs_and_profile_fields
Revises: 003_miewid_embedding_dim
Create Date: 2026-08-18 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "004_logs_and_profile_fields"
down_revision: str | None = "003_miewid_embedding_dim"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("sea_turtle_profile", sa.Column("profile_code", sa.String(length=6), nullable=True))
    op.add_column(
        "sea_turtle_profile",
        sa.Column("current_health_status", sa.String(), nullable=False, server_default="unknown"),
    )
    connection = op.get_bind()
    rows = connection.execute(sa.text("SELECT id FROM sea_turtle_profile")).fetchall()
    used: set[str] = set()
    for row in rows:
        hex_id = str(row[0]).replace("-", "")
        n = int(hex_id[:8], 16) % 1_000_000
        code = f"{n:06d}"
        while code in used:
            n = (n + 1) % 1_000_000
            code = f"{n:06d}"
        used.add(code)
        connection.execute(
            sa.text("UPDATE sea_turtle_profile SET profile_code = :code WHERE id = :id"),
            {"code": code, "id": row[0]},
        )
    op.alter_column("sea_turtle_profile", "profile_code", nullable=False)
    op.create_unique_constraint("uq_sea_turtle_profile_profile_code", "sea_turtle_profile", ["profile_code"])

    op.create_table(
        "turtle_log",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("turtle_id", sa.Uuid(), nullable=True),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("place_name", sa.String(), nullable=False),
        sa.Column("latitude", sa.Float(), nullable=True),
        sa.Column("longitude", sa.Float(), nullable=True),
        sa.Column("status_kind", sa.String(), nullable=False),
        sa.Column("total_eggs", sa.Integer(), nullable=True),
        sa.Column("is_injured", sa.Boolean(), nullable=True),
        sa.Column("suspected_cause", sa.Text(), nullable=True),
        sa.Column("status_other", sa.Text(), nullable=True),
        sa.Column("body_condition", sa.String(), nullable=True),
        sa.Column("body_condition_notes", sa.Text(), nullable=True),
        sa.Column("behavior", sa.Text(), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("curved_carapace_length", sa.Float(), nullable=True),
        sa.Column("curved_carapace_width", sa.Float(), nullable=True),
        sa.Column("weight", sa.Float(), nullable=True),
        sa.Column("meta_created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("meta_edited_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("meta_deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "("
            "status_kind = 'sighting' AND total_eggs IS NULL AND is_injured IS NULL "
            "AND suspected_cause IS NULL"
            ") OR ("
            "status_kind = 'nesting' AND is_injured IS NULL AND suspected_cause IS NULL"
            ") OR ("
            "status_kind = 'stranded' AND total_eggs IS NULL AND suspected_cause IS NULL"
            ") OR ("
            "status_kind = 'deceased' AND total_eggs IS NULL AND is_injured IS NULL"
            ") OR ("
            "status_kind IN ('false_crawl', 'other')"
            ")",
            name="status_payload_valid",
        ),
        sa.ForeignKeyConstraint(["turtle_id"], ["sea_turtle_profile.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_turtle_log_turtle_timestamp", "turtle_log", ["turtle_id", "timestamp"])

    op.create_table(
        "body_marking",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("log_id", sa.Uuid(), nullable=False),
        sa.Column("region", sa.String(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("severity", sa.String(), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("is_permanent", sa.Boolean(), nullable=False),
        sa.Column("meta_created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("meta_edited_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("meta_deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["log_id"], ["turtle_log.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "log_photo",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("log_id", sa.Uuid(), nullable=False),
        sa.Column("marking_id", sa.Uuid(), nullable=True),
        sa.Column("storage_key", sa.String(), nullable=False),
        sa.Column("capture_date", sa.DateTime(timezone=True), nullable=False),
        sa.Column("meta_created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("meta_edited_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("meta_deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["log_id"], ["turtle_log.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["marking_id"], ["body_marking.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    op.drop_table("log_photo")
    op.drop_table("body_marking")
    op.drop_index("ix_turtle_log_turtle_timestamp", table_name="turtle_log")
    op.drop_table("turtle_log")
    op.drop_constraint("uq_sea_turtle_profile_profile_code", "sea_turtle_profile", type_="unique")
    op.drop_column("sea_turtle_profile", "current_health_status")
    op.drop_column("sea_turtle_profile", "profile_code")
