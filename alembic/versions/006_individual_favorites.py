"""add per-user individual favorites"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "006_individual_favorites"
down_revision: str | None = "005_log_identification_method"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "individual_favorite",
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("individual_id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["individual_id"], ["sea_turtle_profile.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("user_id", "individual_id"),
    )


def downgrade() -> None:
    op.drop_table("individual_favorite")
