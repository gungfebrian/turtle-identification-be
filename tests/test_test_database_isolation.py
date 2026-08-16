from sqlalchemy.engine.url import make_url

from app.core.config import get_settings
from tests.conftest import TEST_DATABASE_URL


def test_pytest_uses_a_database_other_than_the_app_database():
    test_db = make_url(TEST_DATABASE_URL).database
    app_db = make_url(get_settings().database_url).database
    assert test_db != app_db
