from pathlib import Path

from alembic.config import Config
from alembic.runtime.environment import EnvironmentContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text

from app.db.base import Base
import app.models  # noqa: F401
from tests.conftest import TEST_DATABASE_URL

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "alembic_verify_004_005"
META_COLUMNS = {"meta_created_at", "meta_edited_at", "meta_deleted_at"}
LOG_TABLES = ("turtle_log", "body_marking", "log_photo")


def _alembic_script() -> tuple[Config, ScriptDirectory]:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "alembic"))
    return config, ScriptDirectory.from_config(config)


def _run_alembic(connection, target: str, *, upgrade: bool) -> None:
    config, script = _alembic_script()

    def fn(rev, context):
        if upgrade:
            return script._upgrade_revs(target, rev)
        return script._downgrade_revs(target, rev)

    context = EnvironmentContext(config, script)
    context.configure(
        connection=connection,
        target_metadata=Base.metadata,
        fn=fn,
        version_table_schema=SCHEMA,
    )
    with context.begin_transaction():
        context.run_migrations()


def _table_columns(inspector, table: str) -> set[str]:
    return {column["name"] for column in inspector.get_columns(table, schema=SCHEMA)}


def test_revisions_004_and_005_add_log_tables_meta_columns_and_indexes():
    engine = create_engine(TEST_DATABASE_URL)
    try:
        with engine.begin() as conn:
            conn.execute(text(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE"))
            conn.execute(text(f"CREATE SCHEMA {SCHEMA}"))

        with engine.connect() as conn:
            conn.execute(text(f"SET search_path TO {SCHEMA}, public"))
            _run_alembic(conn, "head", upgrade=True)
            conn.commit()

            inspector = inspect(conn)
            tables = set(inspector.get_table_names(schema=SCHEMA))
            for table in LOG_TABLES:
                assert table in tables
                assert META_COLUMNS <= _table_columns(inspector, table)

            turtle_log_columns = _table_columns(inspector, "turtle_log")
            assert {"identification_method", "match_confidence"} <= turtle_log_columns
            index_names = {
                index["name"] for index in inspector.get_indexes("turtle_log", schema=SCHEMA)
            }
            assert "ix_turtle_log_turtle_timestamp" in index_names

            profile_columns = _table_columns(inspector, "sea_turtle_profile")
            assert {"profile_code", "current_health_status"} <= profile_columns
            unique = {
                constraint["name"]
                for constraint in inspector.get_unique_constraints(
                    "sea_turtle_profile", schema=SCHEMA
                )
            }
            assert "uq_sea_turtle_profile_profile_code" in unique

            _run_alembic(conn, "003_miewid_embedding_dim", upgrade=False)
            conn.commit()
            inspector = inspect(conn)
            tables = set(inspector.get_table_names(schema=SCHEMA))
            for table in LOG_TABLES:
                assert table not in tables
            profile_columns = _table_columns(inspector, "sea_turtle_profile")
            assert "profile_code" not in profile_columns
            assert "current_health_status" not in profile_columns

            _run_alembic(conn, "head", upgrade=True)
            conn.commit()
            inspector = inspect(conn)
            tables = set(inspector.get_table_names(schema=SCHEMA))
            for table in LOG_TABLES:
                assert table in tables
                assert META_COLUMNS <= _table_columns(inspector, table)
            assert {"identification_method", "match_confidence"} <= _table_columns(
                inspector, "turtle_log"
            )
    finally:
        with engine.begin() as conn:
            conn.execute(text(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE"))
        engine.dispose()
