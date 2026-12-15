from clinic_agent.config import Settings


def test_env_overrides_defaults(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@db:5432/x")
    monkeypatch.setenv("CLINIC_ID", "7")

    settings = Settings(_env_file=None)

    assert settings.database_url == "postgresql://u:p@db:5432/x"
    assert settings.clinic_id == 7
