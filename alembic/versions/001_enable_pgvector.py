"""enable pgvector extension

Revision ID: 001_enable_pgvector
Revises:
Create Date: 2026-08-11 15:45:00.000000

"""

from collections.abc import Sequence

from alembic import op

revision: str = "001_enable_pgvector"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")


def downgrade() -> None:
    op.execute("DROP EXTENSION IF EXISTS vector")
