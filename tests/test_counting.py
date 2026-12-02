"""Kirish/chiqish sanash mantiqi testlari.  Ishga tushirish:  python -m unittest discover -s tests -v"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import random  # noqa: E402

from counting import (DoorLearner, DoorZoneCounter, LineCrossCounter, box_iou, legacy_to_line,  # noqa: E402
                      replay_tracks, validate_door, validate_line)

W, H = 1280, 720
# Gorizontal chiziq kadr o'rtasida, chapdan o'ngga: A = past (klinika ichi), B = yuqori (tashqari)
DOOR = {"x1": 0.1, "y1": 0.5, "x2": 0.9, "y2": 0.5}
ENTRY = "B"    # odamlar yuqoridan (B) kirib keladi


def make(line=DOOR, entry=ENTRY):
    c = LineCrossCounter()
    c.configure(line, entry, W, H)
    return c


def walk(c, tid, points, t0=0.0, dt=0.1):
    """Track'ni nuqtalar bo'ylab yurgizadi. (qarorlar, oxirgi vaqt)."""
    out, t = [], t0
    for x, y in points:
        out += c.update(tid, x, y, t)
        t += dt
    return out, t


def line_y(a, b, step=20):
    s = step if b > a else -step
    return list(range(a, b + s, s))


def summary(decisions):
    return [(d.kind, d.direction) for d in decisions]


def net(decisions):
    n = {"in": 0, "out": 0}
    for d in decisions:
        n[d.direction] += 1 if d.kind == "count" else -1
    return n


class CrossingTests(unittest.TestCase):
    # 1
    def test_1_entry_to_inside_is_in(self):
        c = make()
        d, _ = walk(c, 1, [(640, y) for y in line_y(150, 600)])
        self.assertEqual(summary(d), [("count", "in")])

    # 2
    def test_2_inside_to_entry_is_out(self):
        c = make()
        d, _ = walk(c, 1, [(640, y) for y in line_y(600, 150)])
        self.assertEqual(summary(d), [("count", "out")])

    # 3
    def test_3_standing_on_line_makes_no_event(self):
        c = make()
        pts = [(640, y) for y in line_y(150, 340)] + [(640 + (i % 5), 355 + (i % 7)) for i in range(80)]
        d, _ = walk(c, 1, pts)
        self.assertEqual(d, [])

    # 4
    def test_4_crossing_twice_quickly_cancels(self):
        c = make()
        d, _ = walk(c, 1, [(640, y) for y in line_y(150, 600) + line_y(600, 150)])
        self.assertEqual(summary(d), [("count", "in"), ("cancel", "in")])
        self.assertEqual(net(d), {"in": 0, "out": 0})

    def test_4b_in_out_in_quickly_counts_once(self):
        c = make()
        pts = line_y(150, 600) + line_y(600, 150) + line_y(150, 600)
        d, _ = walk(c, 1, [(640, y) for y in pts])
        self.assertEqual(net(d), {"in": 1, "out": 0})

    def test_4c_cancel_carries_event_ref(self):
        c = make()
        d1, t = walk(c, 1, [(640, y) for y in line_y(150, 600)])
        c.set_ref(1, 42)
        d2, _ = walk(c, 1, [(640, y) for y in line_y(600, 150)], t0=t)
        self.assertEqual((d2[0].kind, d2[0].ref), ("cancel", 42))

    def test_4d_real_return_after_a_while_is_out(self):
        c = make()
        d1, t = walk(c, 1, [(640, y) for y in line_y(150, 600)])
        d2, t = walk(c, 1, [(640, 600)] * 80, t0=t)          # 8 soniya ichkarida
        d3, _ = walk(c, 1, [(640, y) for y in line_y(600, 150)], t0=t)
        self.assertEqual(summary(d1 + d2 + d3), [("count", "in"), ("count", "out")])

    # 5
    def test_5_turning_back_before_line(self):
        c = make()
        d, _ = walk(c, 1, [(640, y) for y in line_y(150, 340) + line_y(340, 150)])
        self.assertEqual(d, [])

    def test_5b_single_frame_over_line_is_jitter(self):
        c = make()
        pts = line_y(150, 340) + [400] + line_y(340, 150)       # bitta kadr narigi tomonda
        d, _ = walk(c, 1, [(640, y) for y in pts])
        self.assertEqual(d, [])

    # 6
    def test_6_two_people_at_once_counted_separately(self):
        c = make()
        down, up = line_y(150, 600), line_y(600, 150)
        out, t = [], 0.0
        for y1, y2 in zip(down, up):
            out += c.update(1, 500, y1, t)
            out += c.update(2, 780, y2, t)
            t += 0.1
        self.assertEqual(sorted((d.tid, d.kind, d.direction) for d in out),
                         [(1, "count", "in"), (2, "count", "out")])

    # 7
    def test_7_loitering_around_line_no_extra_events(self):
        c = make()
        pts = line_y(150, 300)
        for _ in range(6):                                       # ~6 marta u yoqdan-bu yoqqa
            pts += line_y(300, 440) + line_y(440, 300)
        d, _ = walk(c, 1, [(640, y) for y in pts])
        self.assertEqual(net(d), {"in": 0, "out": 0})            # tashqarida qoldi
        d2, _ = walk(c, 1, [(640, y) for y in line_y(300, 600)], t0=100)
        self.assertEqual(net(d + d2), {"in": 1, "out": 0})       # oxirida kirdi — bitta KIRDI

    # qo'shimcha
    def test_angled_line(self):
        c = make({"x1": 0.2, "y1": 0.2, "x2": 0.8, "y2": 0.8}, "A")
        # A tomoni = chiziqdan pastda-chapda (ishorali masofa > 0); A -> B = KIRDI
        pts = [(400 - i * 0 + i * 25, 500 - i * 25) for i in range(16)]
        d, _ = walk(c, 1, pts)
        self.assertEqual(summary(d), [("count", "in")])

    def test_walking_around_line_end_is_not_a_crossing(self):
        c = make({"x1": 0.4, "y1": 0.5, "x2": 0.6, "y2": 0.5}, ENTRY)   # qisqa chiziq
        pts = [(100, y) for y in line_y(150, 600)]                       # chiziqdan ancha chapdan
        d, _ = walk(c, 1, pts)
        self.assertEqual(d, [])

    def test_new_track_needs_min_frames(self):
        # faqat 2 kadr ko'ringan "odam" (soya, yolg'on aniqlash) chiziqdan o'tib yo'qolsa ham sanalmaydi
        c = make()
        d, t = walk(c, 1, [(640, 300), (640, 420)])
        self.assertEqual(d + c.expire(t + 1.5), [])

    def test_crossed_then_left_frame_is_counted(self):
        c = make()
        pts = line_y(150, 340) + [420]                          # o'tdi va darhol yo'qoldi
        d, t = walk(c, 1, [(640, y) for y in pts])
        self.assertEqual(d, [])
        self.assertEqual(summary(c.expire(t + 1.5)), [("count", "in")])

    def test_reconfigure_resets_state(self):
        c = make()
        walk(c, 1, [(640, y) for y in line_y(150, 300)])
        c.configure({"x1": 0.5, "y1": 0.1, "x2": 0.5, "y2": 0.9}, "A", W, H)
        self.assertEqual(c.tracks, {})

    def test_validate_line(self):
        self.assertRaises(ValueError, validate_line, {"x1": 0.5, "y1": 0.5, "x2": 0.51, "y2": 0.5})
        self.assertRaises(ValueError, validate_line, {"x1": -1, "y1": 0, "x2": 1, "y2": 1})
        self.assertRaises(ValueError, validate_line, None)


DOOR = {"x1": 0.4, "y1": 0.2, "x2": 0.6, "y2": 0.8}   # px: x 512..768, y 144..576


def door_counter():
    c = DoorZoneCounter()
    c.configure(DOOR, W, H)
    return c


def box(cx, cy=360, h=300, w=100):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def go(c, tid, xs, t0=0.0, dt=0.1, **kw):
    out, t = [], t0
    for x in xs:
        out += c.update(tid, box(x, **kw), t)
        t += dt
    return out, t


class DoorZoneTests(unittest.TestCase):
    """Kamera xona ichida, eshikka qaragan."""

    def test_enter_from_door_into_room_is_in(self):
        c = door_counter()
        d, t = go(c, 1, range(640, 150, -30))
        self.assertEqual(summary(d), [("count", "in")])
        self.assertEqual(c.expire(t + 2), [])                    # xonada yo'qolsa — hech narsa

    def test_enter_and_walk_straight_to_camera_is_in(self):
        # eshikdan kirib, to'g'ri kameraga qarab yurdi: x o'zgarmaydi, oyog'i pastga tushadi, ramka kattalashadi
        c = door_counter()
        out, t = [], 0.0
        for i in range(15):
            h = 300 + i * 18
            out += c.update(1, box(640, cy=360 + i * 14, h=h), t)
            t += 0.1
        self.assertEqual(summary(out), [("count", "in")])

    def test_walk_straight_from_camera_to_door_is_out(self):
        c = door_counter()
        out, t = [], 0.0
        for i in reversed(range(15)):
            out += c.update(1, box(640, cy=360 + i * 14, h=300 + i * 18), t)
            t += 0.1
        self.assertEqual(summary(out + c.expire(t + 1.5)), [("count", "out")])

    def test_walk_to_door_and_disappear_is_out(self):
        c = door_counter()
        d, t = go(c, 1, range(150, 660, 30))
        self.assertEqual(d, [])
        self.assertEqual(summary(c.expire(t + 1.5)), [("count", "out")])

    def test_passing_in_front_of_door_inside_room(self):
        c = door_counter()
        d, t = go(c, 1, list(range(150, 1150, 30)))
        self.assertEqual(d + c.expire(t + 2), [])

    def test_person_close_to_camera_covering_door(self):
        c = door_counter()
        d, t = go(c, 1, range(100, 700, 30), h=700, w=300)       # katta ramka, kamera oldida
        self.assertEqual(d + c.expire(t + 2), [])

    def test_stand_in_doorway_and_go_back_out(self):
        c = door_counter()
        d, t = go(c, 1, [640] * 30 + [600, 620, 640])
        self.assertEqual(d + c.expire(t + 2), [])

    def test_enter_and_leave_quickly_cancels(self):
        c = door_counter()
        d, t = go(c, 1, list(range(640, 300, -40)) + list(range(300, 680, 40)))
        d += c.expire(t + 1.2)
        self.assertEqual(summary(d), [("count", "in"), ("cancel", "in")])

    def test_enter_stay_then_leave_is_in_and_out(self):
        c = door_counter()
        d, t = go(c, 1, range(640, 200, -40))
        d2, t = go(c, 1, [200] * 100, t0=t)                       # 10 soniya xonada
        d3, t = go(c, 1, range(200, 680, 40), t0=t)
        d4 = c.expire(t + 1.5)
        self.assertEqual(summary(d + d2 + d3 + d4), [("count", "in"), ("count", "out")])

    def test_two_people_at_once(self):
        c = door_counter()
        out, t = [], 0.0
        for a, b in zip(range(640, 150, -30), range(150, 640, 30)):
            out += c.update(1, box(a), t)
            out += c.update(2, box(b, cy=380), t)
            t += 0.1
        out += c.expire(t + 1.5)
        self.assertEqual(sorted((d.tid, d.kind, d.direction) for d in out),
                         [(1, "count", "in"), (2, "count", "out")])

    def test_id_switch_in_doorway_counts_once(self):
        c = door_counter()
        d1, t = go(c, 1, [640, 630, 620])                          # 1-track eshikda yo'qoldi
        d2, t = go(c, 2, range(620, 150, -30), t0=t + 0.3)         # 2-track davom etdi
        d = d1 + d2 + c.expire(t + 2)
        self.assertEqual(summary(d), [("count", "in")])

    def test_jitter_at_door_edge_no_event(self):
        c = door_counter()
        d, t = go(c, 1, [200, 300] + [470, 500, 470, 500] * 10 + [300, 200])
        self.assertEqual(d + c.expire(t + 2), [])

    def test_validate_door(self):
        self.assertEqual(validate_door({"x1": 0.6, "y1": 0.8, "x2": 0.4, "y2": 0.2}),
                         {"x1": 0.4, "y1": 0.2, "x2": 0.6, "y2": 0.8})
        self.assertRaises(ValueError, validate_door, {"x1": 0.4, "y1": 0.2, "x2": 0.41, "y2": 0.8})
        self.assertRaises(ValueError, validate_door, {"x1": 0.4})


TRUE_DOOR = {"x1": 0.44, "y1": 0.18, "x2": 0.56, "y2": 0.72}   # haqiqiy eshik (0..1)


def norm_box(cx, cy, h):
    w = h * 0.35
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def trajectory(a, b, t0=0.0, n=20, ha=0.4, hb=0.6, dt=0.15):
    """a -> b to'g'ri chiziq bo'ylab yurish; uzoqda (eshikda) kichik, yaqinda katta."""
    out = []
    for i in range(n):
        k = i / (n - 1)
        out.append((t0 + i * dt, norm_box(a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, ha + (hb - ha) * k)))
    return out


def room_point(rng):
    return (rng.uniform(0.12, 0.88), rng.uniform(0.55, 0.65))


DOOR_PT = (0.5, 0.45)


class DoorLearnerTests(unittest.TestCase):
    def feed(self, learner, rng, enters=6, exits=6, noise=8, door=DOOR_PT):
        t = 0.0
        for _ in range(enters):
            learner.observe(trajectory((door[0] + rng.uniform(-.01, .01), door[1]), room_point(rng), t0=t)); t += 10
        for _ in range(exits):
            learner.observe(trajectory(room_point(rng), (door[0] + rng.uniform(-.01, .01), door[1]), t0=t,
                                       ha=0.6, hb=0.4)); t += 10
        for _ in range(noise):                   # xona ichida bir joydan boshqa joyga yurganlar
            learner.observe(trajectory(room_point(rng), room_point(rng), t0=t, ha=0.6, hb=0.6)); t += 10

    def test_learns_door_from_people(self):
        rng = random.Random(1)
        L = DoorLearner()
        self.feed(L, rng)
        est = L.estimate()
        self.assertTrue(est["ready"], est)
        d = est["door"]
        self.assertTrue(d["x1"] <= 0.5 <= d["x2"] and d["y1"] <= 0.45 <= d["y2"], d)
        self.assertLess(d["x2"] - d["x1"], 0.35)           # butun xonani emas, eshikni topdi
        self.assertGreater(box_iou(d, TRUE_DOOR), 0.3, d)

    def test_not_ready_with_too_few_people(self):
        rng = random.Random(2)
        L = DoorLearner()
        self.feed(L, rng, enters=2, exits=2, noise=3)
        est = L.estimate()
        self.assertFalse(est["ready"])
        self.assertLess(est["progress"], 1.0)

    def test_needs_both_entries_and_exits(self):
        rng = random.Random(3)
        L = DoorLearner()
        self.feed(L, rng, enters=12, exits=0, noise=0)
        self.assertFalse(L.estimate()["ready"])

    def test_sitting_people_are_ignored(self):
        L = DoorLearner()
        sit = [(i * 0.5, norm_box(0.3, 0.6, 0.5)) for i in range(60)]   # 30 soniya joyida
        self.assertFalse(L.observe(sit))
        self.assertEqual(L.events, [])

    def test_frame_edge_exits_are_ignored(self):
        L = DoorLearner()
        L.observe(trajectory((0.5, 0.6), (0.02, 0.6), ha=0.6, hb=0.6))   # kadr chetidan chiqib ketdi
        self.assertEqual([e["k"] for e in L.events], ["birth"])

    def test_adapts_when_camera_moves(self):
        rng = random.Random(4)
        L = DoorLearner()
        self.feed(L, rng)
        old = L.estimate()["door"]
        for _ in range(12):                                  # kamera surildi — eshik endi chapda
            self.feed(L, rng, enters=2, exits=2, noise=1, door=(0.25, 0.45))
        new = L.estimate()
        self.assertTrue(new["ready"])
        self.assertLess(box_iou(old, new["door"]), 0.2)
        self.assertTrue(new["door"]["x1"] <= 0.25 <= new["door"]["x2"])

    def test_replay_backlog_counts_in_and_out_with_original_time(self):
        rng = random.Random(5)
        tracks = {
            1: trajectory(DOOR_PT, room_point(rng), t0=100),                   # kirdi
            2: trajectory(room_point(rng), DOOR_PT, t0=200, ha=0.6, hb=0.4),   # chiqdi
            3: trajectory(room_point(rng), room_point(rng), t0=300, ha=0.6, hb=0.6),   # xonada yurdi
        }
        ev = replay_tracks(TRUE_DOOR, tracks, W, H)
        self.assertEqual([(d, tid) for _, d, tid in ev], [("in", 1), ("out", 2)])
        self.assertTrue(100 <= ev[0][0] < 104 and 200 <= ev[1][0] < 205)


class LegacyTests(unittest.TestCase):
    def test_legacy_vertical_left_to_right_was_in(self):
        line, entry = legacy_to_line("vertical", 0.5, False)
        c = make(line, entry)
        d, _ = walk(c, 1, [(x, 360) for x in range(300, 1000, 25)])
        self.assertEqual(summary(d), [("count", "in")])

    def test_legacy_vertical_inverted(self):
        line, entry = legacy_to_line("vertical", 0.5, True)
        c = make(line, entry)
        d, _ = walk(c, 1, [(x, 360) for x in range(300, 1000, 25)])
        self.assertEqual(summary(d), [("count", "out")])

    def test_legacy_horizontal_top_to_bottom_was_in(self):
        line, entry = legacy_to_line("horizontal", 0.5, False)
        c = make(line, entry)
        d, _ = walk(c, 1, [(640, y) for y in line_y(150, 600)])
        self.assertEqual(summary(d), [("count", "in")])


class SettingsTests(unittest.TestCase):
    """8: dastur qayta ishga tushganda sozlamalar saqlanib qoladi; eski format avtomatik o'tadi."""

    @classmethod
    def setUpClass(cls):
        import app  # noqa: WPS433 — og'ir import faqat shu test uchun
        cls.Settings = app.Settings

    def test_8_settings_persist_across_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "settings.json"
            s = self.Settings(p)
            line = {"x1": 0.2, "y1": 0.3, "x2": 0.7, "y2": 0.6}
            s.update({"line": line, "entry_side": "B"})
            s2 = self.Settings(p)                            # "qayta ishga tushirish"
            self.assertEqual(s2.get()["line"], line)
            self.assertEqual((s2.get()["entry_side"], s2.get()["exit_side"]), ("B", "A"))

    def test_legacy_file_is_migrated_with_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "settings.json"
            p.write_text(json.dumps({"source": "rtsp://x", "orientation": "horizontal",
                                     "position": 0.6, "invert": True, "confidence": 0.4}))
            s = self.Settings(p).get()
            self.assertEqual(s["source"], "rtsp://x")
            self.assertEqual(s["line"], {"x1": 0.05, "y1": 0.6, "x2": 0.95, "y2": 0.6})
            self.assertEqual(s["entry_side"], "A")
            on_disk = json.loads(p.read_text())
            self.assertNotIn("orientation", on_disk)
            self.assertTrue(p.with_suffix(".json.bak").exists())

    def test_door_settings_persist_and_default_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "settings.json"
            self.assertEqual(self.Settings(p).get()["mode"], "door")
            door = {"x1": 0.3, "y1": 0.1, "x2": 0.5, "y2": 0.9}
            self.Settings(p).update({"mode": "door", "door": door})
            s = self.Settings(p).get()
            self.assertEqual((s["mode"], s["door"]), ("door", door))
            self.assertRaises(ValueError, self.Settings(p).update, {"mode": "x"})

    def test_door_source_auto_by_default_manual_after_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "settings.json"
            self.assertEqual(self.Settings(p).get()["door_source"], "auto")
            s = self.Settings(p).update({"door": {"x1": 0.3, "y1": 0.1, "x2": 0.5, "y2": 0.9}})
            self.assertEqual(s["door_source"], "manual")
            self.assertEqual(self.Settings(p).update({"door_source": "auto"})["door_source"], "auto")
            self.assertRaises(ValueError, self.Settings(p).update, {"door_source": None})

    def test_existing_manual_door_stays_manual(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "settings.json"
            p.write_text(json.dumps({"mode": "door", "door": {"x1": 0.3, "y1": 0.1, "x2": 0.5, "y2": 0.9}}))
            self.assertEqual(self.Settings(p).get()["door_source"], "manual")

    def test_corrupt_file_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "settings.json"
            p.write_text("{buzilgan json")
            s = self.Settings(p).get()
            self.assertEqual(s["entry_side"], "A")

    def test_exit_side_only_and_bad_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = self.Settings(Path(tmp) / "settings.json")
            self.assertEqual(s.update({"exit_side": "A"})["entry_side"], "B")
            self.assertRaises(ValueError, s.update, {"entry_side": "C"})
            self.assertRaises(ValueError, s.update, {"line": {"x1": 0, "y1": 0, "x2": 0, "y2": 0}})
            self.assertEqual(s.get()["entry_side"], "B")      # xato so'rov sozlamani buzmadi


if __name__ == "__main__":
    unittest.main()
