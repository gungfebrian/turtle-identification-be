import io
import os
from collections.abc import Generator
from uuid import uuid4

# Keep pytest fast: do not load torch models unless a test opts in.
os.environ.setdefault("ML_MODELS_ENABLED", "false")

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine, text
from sqlalchemy.engine.url import make_url
from sqlalchemy.orm import Session, sessionmaker

from app.api.deps import get_db, get_settings_dep
from app.core.config import Settings, get_settings
from app.db.base import Base
import app.models  # noqa: F401
from app.main import app

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql+psycopg://postgres:postgres@localhost:5432/turtle_identification_api_test",
)


def ensure_database_exists(url: str) -> None:
    sa_url = make_url(url)
    db_name = sa_url.database
    if not db_name:
        raise ValueError("TEST_DATABASE_URL must include a database name")
    admin_engine = create_engine(
        sa_url.set(database="postgres"),
        isolation_level="AUTOCOMMIT",
    )
    try:
        with admin_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": db_name},
            ).scalar()
            if not exists:
                quoted = db_name.replace('"', '""')
                conn.execute(text(f'CREATE DATABASE "{quoted}"'))
    finally:
        admin_engine.dispose()


@pytest.fixture(scope="session")
def engine():
    ensure_database_exists(TEST_DATABASE_URL)
    eng = create_engine(TEST_DATABASE_URL)
    with eng.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()
    Base.metadata.drop_all(eng)
    Base.metadata.create_all(eng)
    yield eng
    Base.metadata.drop_all(eng)


@pytest.fixture
def db_session(engine) -> Generator[Session, None, None]:
    connection = engine.connect()
    transaction = connection.begin()
    SessionLocal = sessionmaker(bind=connection)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


@pytest.fixture
def media_root(tmp_path):
    return tmp_path / "media"


@pytest.fixture
def test_settings(media_root) -> Settings:
    return Settings(
        database_url=TEST_DATABASE_URL,
        media_root=str(media_root),
        max_image_bytes=1024 * 1024,
        ml_models_enabled=False,
    )


@pytest.fixture
def client(db_session, test_settings) -> Generator[TestClient, None, None]:
    def override_get_db() -> Generator[Session, None, None]:
        try:
            yield db_session
        finally:
            pass

    def override_settings() -> Settings:
        return test_settings

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings_dep] = override_settings
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    get_settings.cache_clear()


def make_jpeg_bytes() -> bytes:
    image = Image.new("RGB", (64, 64), color="green")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def sample_individual_payload(**overrides):
    payload = {
        "id": str(uuid4()),
        "name": "Turtle #001",
        "species": "green",
        "sex": "unknown",
        "profile_code": f"{uuid4().int % 1_000_000:06d}",
    }
    payload.update(overrides)
    return payload
