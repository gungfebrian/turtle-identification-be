"""widen turtle_photo.embedding for MiewID-msv3 (2152-d)

Revision ID: 003_miewid_embedding_dim
Revises: 002_individuals
Create Date: 2026-08-16 00:00:00.000000

"""

from collections.abc import Sequence

from alembic import op
from pgvector.sqlalchemy import Vector

revision: str = "003_miewid_embedding_dim"
down_revision: str | None = "002_individuals"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD_DIM = 1536
NEW_DIM = 2152


def upgrade() -> None:
    op.drop_index("ix_turtle_photo_embedding_hnsw", table_name="turtle_photo")
    op.execute("UPDATE turtle_photo SET embedding = NULL")
    op.alter_column(
        "turtle_photo",
        "embedding",
        existing_type=Vector(OLD_DIM),
        type_=Vector(NEW_DIM),
        existing_nullable=True,
    )
    # pgvector HNSW/IVFFlat cap at 2000 dimensions; MiewID is 2152-d.
    # Match already loads embeddings in memory.


def downgrade() -> None:
    op.execute("UPDATE turtle_photo SET embedding = NULL")
    op.alter_column(
        "turtle_photo",
        "embedding",
        existing_type=Vector(NEW_DIM),
        type_=Vector(OLD_DIM),
        existing_nullable=True,
    )
    op.create_index(
        "ix_turtle_photo_embedding_hnsw",
        "turtle_photo",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
