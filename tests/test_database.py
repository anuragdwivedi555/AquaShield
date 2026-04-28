from types import SimpleNamespace


class FakeCursor:
    def __init__(self, fetch_rows=None):
        self.fetch_rows = fetch_rows or []
        self.executed = []

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchall(self):
        return self.fetch_rows

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class FakeConnection:
    def __init__(self, cursor):
        self._cursor = cursor
        self.commit_count = 0

    def cursor(self):
        return self._cursor

    def commit(self):
        self.commit_count += 1

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_save_analysis_record(monkeypatch):
    import src.database as database
    from src.alert_system import Alert

    fake_cursor = FakeCursor()
    fake_connection = FakeConnection(fake_cursor)

    monkeypatch.setattr(database, "_connect", lambda: fake_connection)
    monkeypatch.setattr(
        database,
        "_require_psycopg",
        lambda: (
            None,
            None,
            lambda payload: {"jsonb": payload},
        ),
    )

    alert = Alert(
        level="RED",
        title="Critical Alert",
        message="Take action now",
        actions=["Action 1", "Action 2"],
        timestamp="2026-04-28 10:00:00",
        color="#dc3545",
        icon="CRITICAL",
    )

    record_id = database.save_analysis_record(
        image_sha256="abc123",
        image_bytes=b"image-bytes",
        uploaded_filename="test.png",
        uploaded_mime_type="image/png",
        location="Demo Lake",
        prediction={
            "label": "oil_spill",
            "confidence": 92.3,
            "severity": "High",
            "is_polluted": True,
            "all_probs": {"oil_spill": 92.3},
        },
        alert=alert,
        report="fallback report",
        gemma_enabled=False,
        report_source="fallback",
    )

    assert record_id
    assert len(fake_cursor.executed) == 2
    assert fake_connection.commit_count == 1
    assert "INSERT INTO analysis_records" in fake_cursor.executed[0][0]
    assert "INSERT INTO analysis_alerts" in fake_cursor.executed[1][0]


def test_list_recent_analysis_records(monkeypatch):
    import src.database as database

    rows = [
        {
            "id": "1",
            "created_at": "2026-04-28T10:00:00Z",
            "location": "Demo Lake",
            "uploaded_filename": "test.png",
            "label": "oil_spill",
            "confidence": 92.3,
            "severity": "High",
            "report_source": "fallback",
            "gemma_enabled": False,
            "alert_level": "RED",
            "alert_title": "Critical Alert",
        }
    ]
    fake_cursor = FakeCursor(fetch_rows=rows)
    fake_connection = FakeConnection(fake_cursor)

    monkeypatch.setattr(database, "_connect", lambda: fake_connection)

    result = database.list_recent_analysis_records(limit=5)

    assert result == rows
    assert len(fake_cursor.executed) == 1
    assert "SELECT" in fake_cursor.executed[0][0]
