"""Study-data download: the recordings that exist only on this server (liquidations, order-book snapshots, every
recorded grind and signal) as one zip of CSV files, streamed from the read-only database so nothing is written to
disk and memory stays flat. Reads one coin at a time, so no long transaction blocks the scanner's writes."""
from __future__ import annotations

import csv
import io
import json
import sqlite3
import time
import zipfile
from pathlib import Path
from typing import Iterator

DAY = 86_400_000
# table -> True if it is read coin by coin (has symbol + ts). An allow-list: settings, models and chats are not in it.
TABLES = {"liquidations": True, "book_snapshots": True, "grind_live": True, "signals": False, "signal_plans": False,
          "signal_anatomy": False}
FLUSH = 256 * 1024


class _Sink(io.RawIOBase):
    """A write-only stream zipfile can write to; what was written is taken out in pieces."""

    def __init__(self):
        self.buf = bytearray()

    def writable(self):
        return True

    def write(self, b):
        self.buf += b
        return len(b)

    def take(self) -> bytes:
        out, self.buf = bytes(self.buf), bytearray()
        return out


def _rows(conn: sqlite3.Connection, table: str, by_symbol: bool, since: int) -> Iterator[list[tuple]]:
    if not by_symbol:
        yield conn.execute(f"SELECT * FROM {table}").fetchall()
        return
    for (sym,) in conn.execute(f"SELECT DISTINCT symbol FROM {table}").fetchall():
        yield conn.execute(f"SELECT * FROM {table} WHERE symbol=? AND ts>=? ORDER BY ts", (sym, since)).fetchall()
        time.sleep(0.01)                               # leave the single CPU to the scanner


def stream_zip(db_path: Path, days: int = 90, now: int | None = None) -> Iterator[bytes]:
    now = now or int(time.time() * 1000)
    since = now - days * DAY
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=30,
                           check_same_thread=False)       # each chunk may be read on a different pool thread, one at a time
    sink = _Sink()
    counts = {}
    try:
        have = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        with zipfile.ZipFile(sink, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for table, by_symbol in TABLES.items():
                if table not in have:
                    continue
                n = 0
                with z.open(f"{table}.csv", "w", force_zip64=True) as raw:
                    text = io.TextIOWrapper(raw, encoding="utf-8", newline="", write_through=True)
                    w = csv.writer(text)
                    w.writerow([c[1] for c in conn.execute(f"PRAGMA table_info({table})")])
                    for rows in _rows(conn, table, by_symbol, since):
                        for i in range(0, len(rows), 5000):
                            w.writerows(rows[i:i + 5000])
                            if len(sink.buf) >= FLUSH:
                                yield sink.take()
                        n += len(rows)
                    text.flush()
                    text.detach()
                counts[table] = n
            z.writestr("manifest.json", json.dumps({"created_ts": now, "since_ts": since, "rows": counts}))
        yield sink.take()
    finally:
        conn.close()
