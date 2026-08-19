"""add identification_method and match_confidence on turtle_log

Revision ID: 005_log_identification_method
Revises: 004_logs_and_profile_fields
Create Date: 2026-08-18 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "005_log_identification_method"
down_revision: str | None = "004_logs_and_profile_fields"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("turtle_log", sa.Column("identification_method", sa.String(), nullable=True))
    op.add_column("turtle_log", sa.Column("match_confidence", sa.Float(), nullable=True))


def downgrade() -> None:
    op.drop_column("turtle_log", "match_confidence")
    op.drop_column("turtle_log", "identification_method")
