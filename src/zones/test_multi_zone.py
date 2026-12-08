import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zones.multi_zone import (Zone, VirtualLine, ZoneSet, ZoneMonitor, FORBIDDEN, AUTHORIZED,
                              load_zone_set, save_zone_set, point_in_polygon, segment_crosses_line,
                              ETAT_INTERDIT, ETAT_AUTORISE, ETAT_HORS)

SQUARE = ((0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (0.5, 1.0))


def zs():
    return ZoneSet(
        [Zone("Z1", "Interdite", FORBIDDEN, SQUARE),
         Zone("Z2", "Autorisee", AUTHORIZED, ((0.0, 0.0), (0.6, 0.0), (0.6, 1.0), (0.0, 1.0)))],
        [VirtualLine("L1", "Seuil", (0.5, 0.0), (0.5, 1.0))])


class TestGeometry(unittest.TestCase):
    def test_point_in_polygon(self):
        poly = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
        self.assertTrue(point_in_polygon(5, 5, poly))
        self.assertTrue(point_in_polygon(0, 5, poly))      # bord inclus
        self.assertFalse(point_in_polygon(11, 5, poly))
        concave = np.array([[0, 0], [10, 0], [10, 10], [5, 3], [0, 10]], float)
        self.assertFalse(point_in_polygon(5, 8, concave))

    def test_line_crossing_direction_and_finite_segment(self):
        a, b = (5, -5), (5, 5)
        self.assertEqual(segment_crosses_line((0, 0), (10, 0), a, b), -1)
        self.assertEqual(segment_crosses_line((10, 0), (0, 0), a, b), 1)
        self.assertEqual(segment_crosses_line((0, 20), (10, 20), a, b), 0)   # hors segment
        self.assertEqual(segment_crosses_line((0, 0), (4, 0), a, b), 0)


class TestMonitor(unittest.TestCase):
    def run_path(self, mon, xs, y=360, dt=0.1, t0=0.0):
        evs = []
        for k, x in enumerate(xs):
            _, e = mon.update(t0 + k * dt, (x, y))
            evs += e
        return evs

    def test_states_and_priority(self):
        mon = ZoneMonitor(zs(), 1000, 720)
        self.assertEqual(mon.classify((100, 300))[0], ETAT_AUTORISE)
        self.assertEqual(mon.classify((550, 400))[0], ETAT_INTERDIT)   # recouvrement : interdite prime
        self.assertEqual(mon.classify((10, 10))[0], ETAT_AUTORISE)
        self.assertEqual(ZoneMonitor(ZoneSet([Zone("Z1", "I", FORBIDDEN, SQUARE)]), 1000, 720)
                         .classify((100, 100))[0], ETAT_HORS)

    def test_intrusion_debounce_and_counts(self):
        mon = ZoneMonitor(zs(), 1000, 720, enter_debounce_s=0.2)
        evs = self.run_path(mon, [100, 300, 700, 800, 800, 800, 300])
        kinds = [e.kind for e in evs]
        self.assertEqual(kinds.count("INTRUSION"), 1)
        self.assertEqual(mon.intrusion_count, 1)
        self.assertIn("SORTIE_ZONE", kinds)

    def test_single_frame_spike_is_filtered(self):
        mon = ZoneMonitor(zs(), 1000, 720, enter_debounce_s=0.3)
        evs = self.run_path(mon, [300, 800, 300, 300])
        self.assertNotIn("INTRUSION", [e.kind for e in evs])

    def test_loitering_fires_once(self):
        mon = ZoneMonitor(zs(), 1000, 720, loiter_seconds=1.0)
        evs = self.run_path(mon, [800] * 40)
        self.assertEqual([e.kind for e in evs].count("STATIONNEMENT"), 1)

    def test_gap_resets_stay(self):
        mon = ZoneMonitor(zs(), 1000, 720, loiter_seconds=1.0, gap_timeout_s=1.0)
        self.run_path(mon, [800] * 5)
        _, ev = mon.update(10.0, (800, 360))
        self.assertTrue(any(e.kind == "SORTIE_ZONE" for e in ev) or mon.total_dwell_s["Z1"] < 1)

    def test_line_counts(self):
        mon = ZoneMonitor(zs(), 1000, 720)
        self.run_path(mon, [300, 400, 600, 700])
        self.run_path(mon, [700, 400, 300], t0=10)
        c = mon.line_counts["L1"]
        self.assertEqual((c["positif"], c["negatif"]), (1, 1))


class TestIO(unittest.TestCase):
    def test_roundtrip_and_legacy(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "z.json"
            save_zone_set(zs(), p)
            back = load_zone_set(p)
            self.assertEqual([z.zone_id for z in back.zones], ["Z1", "Z2"])
            self.assertEqual(len(back.lines), 1)
            legacy = Path(d) / "restricted_zone.json"
            legacy.write_text(json.dumps({"points": [{"x": .1, "y": .1}, {"x": .9, "y": .1}, {"x": .5, "y": .9}]}))
            self.assertEqual(load_zone_set(legacy).zones[0].kind, FORBIDDEN)

    def test_rejects_bad_input(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "z.json"
            p.write_text(json.dumps({"zones": [{"id": "A", "points": [{"x": 2, "y": 0}, {"x": 0, "y": 0}, {"x": 0, "y": 1}]}]}))
            with self.assertRaises(ValueError):
                load_zone_set(p)
            with self.assertRaises(FileNotFoundError):
                load_zone_set(Path(d) / "absent.json")


if __name__ == "__main__":
    unittest.main()
