"""Regressiya: bazaga har bir ulanish yopilishi kerak.

VPS'da ulanishlar yopilmay qolib, 1024 ta fayl limitiga yetgan va server "Too many open files" bilan
to'xtab qolgan edi (web app ochilmay qoldi). Bu test har bir sqlite ulanishini kuzatadi.
"""
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import checkin  # noqa: E402
import patients  # noqa: E402
import store  # noqa: E402


class ConnectionLeakTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        store.DB_PATH = Path(self._tmp.name) / "t.db"

    def tearDown(self):
        self._tmp.cleanup()

    def test_every_connection_is_closed(self):
        opened = []
        real_connect = sqlite3.connect

        def tracking_connect(*a, **kw):
            con = real_connect(*a, **kw)
            opened.append(con)
            return con

        with mock.patch.object(store.sqlite3, "connect", tracking_connect):
            store.init()
            patients.init()
            checkin.init()
            pid, _ = patients.create_or_update(55, "Ali Valiyev", "+998901112233")
            v = np.ones(128, np.float32) / np.sqrt(128)
            patients.set_selfie(pid, v)
            for _ in range(20):                 # noutbuk har 3 soniyada shunday so'raydi
                patients.pending_link_sessions(0.0)
                patients.changed_since()
                patients.match_patient(v)
            store.record_event("in", 1)
            store.day_stats(store.today())
        self.assertGreater(len(opened), 60)
        still_open = 0
        for con in opened:
            try:
                con.execute("SELECT 1")
                still_open += 1
            except sqlite3.ProgrammingError:      # "Cannot operate on a closed database" — to'g'ri
                pass
        self.assertEqual(still_open, 0, f"{still_open} ta ulanish yopilmay qoldi")

    def test_error_rolls_back_and_closes(self):
        store.init()
        with self.assertRaises(sqlite3.IntegrityError):
            with store._db() as con:
                con.execute("INSERT INTO events(ts, direction) VALUES ('x', 'in')")
                con.execute("INSERT INTO events(ts, direction) VALUES ('x', 'BAD')")   # CHECK buziladi
        with store._db() as con:
            self.assertEqual(con.execute("SELECT COUNT(*) FROM events").fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
