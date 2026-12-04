"""occupancy_status/reconcile/dwell_stats: KIRDI/CHIQDI juftlash, eskirgan (stale) holatni aniqlash,
qo'lda yopish (reconcile) va kutish vaqti statistikasi."""
import datetime as dt
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import store  # noqa: E402


def ts(hours_ago=0.0):
    return (dt.datetime.now() - dt.timedelta(hours=hours_ago)).strftime("%Y-%m-%d %H:%M:%S")


class OccupancyTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        store.DB_PATH = Path(self._tmp.name) / "t.db"
        store.init()

    def tearDown(self):
        self._tmp.cleanup()

    def test_simple_in_out_pair_not_counted_as_inside(self):
        store.record_event("in", 1, patient_id=101, ts=ts(1.0))
        store.record_event("out", 1, patient_id=101, ts=ts(0.9))
        self.assertEqual(store.occupancy_status()["count"], 0)

    def test_recent_in_without_out_counts_as_confirmed_inside(self):
        store.record_event("in", 1, patient_id=101, ts=ts(0.1))
        status = store.occupancy_status()
        self.assertEqual(status["count"], 1)
        self.assertEqual(status["confidence"], "high")
        self.assertEqual(status["pending"], [])

    def test_stale_in_without_out_is_pending_not_confirmed(self):
        store.record_event("in", 1, patient_id=101, ts=ts(5.0))   # STALE_HOURS=3 dan ko'p
        status = store.occupancy_status()
        self.assertEqual(status["count"], 0)
        self.assertEqual(status["confidence"], "low")
        self.assertEqual(len(status["pending"]), 1)

    def test_reconcile_clears_pending_entry(self):
        store.record_event("in", 1, patient_id=101, ts=ts(5.0))
        eid = store.occupancy_status()["pending"][0]["event_id"]
        n = store.reconcile([eid], reason="qo'lda yopildi")
        self.assertEqual(n, 1)
        status = store.occupancy_status()
        self.assertEqual(status["confidence"], "high")
        self.assertEqual(status["pending"], [])
        self.assertEqual(status["count"], 0)       # reconcile — "ichkarida emas" deb belgilaydi, hisobga qo'shmaydi
        self.assertIsNotNone(status["last_reconciled"])

    def test_reconcile_ignores_unknown_or_out_event_ids(self):
        store.record_event("in", 1, patient_id=101, ts=ts(0.1))
        store.record_event("out", 1, patient_id=101, ts=ts(0.05))
        n = store.reconcile([9999], reason="x")
        self.assertEqual(n, 0)

    def test_double_in_without_out_pairs_fifo_oldest_first(self):
        # Xuddi haqiqiy bug: bitta shaxs ikki marta "kirdi" deb yozilgan (orasida CHIQDI yo'qolgan),
        # keyin bitta CHIQDI keladi — bu eng ESKI ochiq KIRDI bilan juftlanishi kerak.
        store.record_event("in", 7, patient_id=202, ts=ts(2.0))
        store.record_event("in", 19, patient_id=202, ts=ts(1.0))
        store.record_event("out", 21, patient_id=202, ts=ts(0.5))
        status = store.occupancy_status()
        self.assertEqual(status["count"], 1)       # ikkinchi KIRDI hali ochiq, uchinchisi yo'q
        self.assertEqual(status["confidence"], "high")  # 1 soat oldin kirgani hali stale emas

    def test_dwell_stats_buckets_and_average(self):
        store.record_event("in", 1, patient_id=101, ts="2026-01-01 10:00:00")
        store.record_event("out", 1, patient_id=101, ts="2026-01-01 10:00:20")   # 20s -> 0-30s
        store.record_event("in", 2, patient_id=102, ts="2026-01-01 11:00:00")
        store.record_event("out", 2, patient_id=102, ts="2026-01-01 11:07:00")   # 7min -> 5-10min
        d = store.dwell_stats()
        self.assertEqual(d["n"], 2)
        self.assertEqual(d["buckets"]["0-30s"], 1)
        self.assertEqual(d["buckets"]["5-10min"], 1)
        self.assertAlmostEqual(d["avg"], (20 + 420) / 2, places=1)

    def test_dwell_stats_filters_by_day(self):
        store.record_event("in", 1, patient_id=101, ts="2026-01-01 10:00:00")
        store.record_event("out", 1, patient_id=101, ts="2026-01-01 10:00:20")
        store.record_event("in", 2, patient_id=102, ts="2026-01-02 10:00:00")
        store.record_event("out", 2, patient_id=102, ts="2026-01-02 10:00:30")
        self.assertEqual(store.dwell_stats("2026-01-01")["n"], 1)
        self.assertEqual(store.dwell_stats("2026-01-02")["n"], 1)
        self.assertEqual(store.dwell_stats()["n"], 2)

    def test_staff_counted_separately_by_identity(self):
        store.record_event("in", 1, staff_id=5, ts=ts(0.1))
        status = store.occupancy_status()
        self.assertEqual(status["count"], 1)


if __name__ == "__main__":
    unittest.main()
