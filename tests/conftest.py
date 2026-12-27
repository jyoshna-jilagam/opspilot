import shutil, pytest
from app import create_app
from app.config import BASE

@pytest.fixture()
def client(tmp_path):
    db = tmp_path / "t.db"; shutil.copy(BASE / "data" / "opspilot.db", db)
    app = create_app({"DATABASE_URL": f"sqlite:///{db.as_posix()}"})
    from app import security; security._hits.clear()
    return app.test_client()

@pytest.fixture(scope="session")
def order_id():
    import sqlite3
    c = sqlite3.connect(BASE / "data" / "opspilot.db")
    return c.execute("select order_id from orders where status='delivered' limit 1 offset 5000").fetchone()[0]
