"""The study-data download: only behind the login, only the allowed tables, complete and readable."""
import asyncio
import csv
import io
import json
import zipfile

from aiohttp.test_utils import TestClient, TestServer

from lts.config import Config
from lts.dashboard import build_app
from lts.db import DB
from lts.export import stream_zip
from lts.microstructure import ensure_schema

NOW = 1_798_000_000_000
DAY = 86_400_000


def make(tmp_path, n=12_000):
    db = DB(tmp_path / "d.sqlite")
    ensure_schema(db)
    db.executemany("INSERT INTO liquidations VALUES (?,?,?,?,?,?)",
                   [(f"C{i % 3}USDT", NOW - i * 60_000, "long_liq", 1.0, 2.0, 3.5) for i in range(n)])
    db.execute("INSERT INTO liquidations VALUES ('OLDUSDT', ?, 'long_liq', 1, 1, 1)", (NOW - 200 * DAY,))
    db.execute("INSERT INTO book_snapshots(symbol, ts, mid) VALUES ('C0USDT', ?, 1.5)", (NOW,))
    db.set("telegram_secret_like_setting", "do-not-export")
    return db


def test_zip_holds_the_recordings_and_nothing_else(tmp_path):
    make(tmp_path)
    chunks = list(stream_zip(tmp_path / "d.sqlite", 90, NOW))
    z = zipfile.ZipFile(io.BytesIO(b"".join(chunks)))
    assert z.testzip() is None
    rows = list(csv.DictReader(io.TextIOWrapper(z.open("liquidations.csv"), "utf-8")))
    assert len(rows) == 12_000 and {r["symbol"] for r in rows} == {"C0USDT", "C1USDT", "C2USDT"} and rows[0]["usd"] == "3.5"
    m = json.loads(z.read("manifest.json"))
    assert m["rows"]["liquidations"] == 12_000 and m["rows"]["book_snapshots"] == 1
    assert "kv.csv" not in z.namelist() and not any(b"do-not-export" in z.read(n) for n in z.namelist())


def test_download_needs_the_login(tmp_path):
    make(tmp_path, 100)
    cfg = Config()
    cfg.storage.db_path = str(tmp_path / "d.sqlite")

    async def go():
        app = build_app(cfg, password="correct horse", need_login=True, cookie_secure=False)
        async with TestClient(TestServer(app)) as c:
            assert (await c.get("/api/export")).status == 401
            assert (await c.post("/login", json={"password": "correct horse"})).status == 200
            r = await c.get("/api/export?days=400000")
            assert r.status == 200 and "lts-study-data.zip" in r.headers["Content-Disposition"]
            z = zipfile.ZipFile(io.BytesIO(await r.read()))
            assert z.testzip() is None and "liquidations.csv" in z.namelist()
            assert (await c.get("/api/export?days=x")).status == 400
            gone = await c.get("/api/export")                           # a browser that leaves half-way ...
            gone.close()
            for _ in range(50):
                r = await c.get("/api/export")
                if r.status == 200:
                    break
                await asyncio.sleep(0.05)
            assert r.status == 200 and zipfile.ZipFile(io.BytesIO(await r.read())).testzip() is None   # ... frees the slot
    asyncio.run(go())
