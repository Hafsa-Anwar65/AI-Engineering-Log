import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine
from sqlmodel.pool import StaticPool

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("BRAIN_API_KEY", "test-key")

from brain_api import main  # noqa: E402
from brain_api.db import get_session  # noqa: E402


@pytest.fixture
def client():
    """Each test gets its own empty in-memory database."""
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)

    def test_session():
        with Session(engine) as s:
            yield s

    main.API_KEY = "test-key"
    main.app.dependency_overrides[get_session] = test_session
    with TestClient(main.app) as c:
        c.headers["X-API-Key"] = "test-key"
        yield c
    main.app.dependency_overrides.clear()
