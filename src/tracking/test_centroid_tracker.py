import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracking.centroid_tracker import CentroidTracker


class TestTracker(unittest.TestCase):
    def test_ids_stable_and_new_id_for_newcomer(self):
        tr = CentroidTracker(max_distance_px=50, max_missing_s=1.0)
        a = tr.update(0.0, [(100, 100), (400, 100)])
        b = tr.update(0.1, [(405, 102), (108, 100)])
        self.assertEqual(b[0][0], a[1][0]); self.assertEqual(b[1][0], a[0][0])
        c = tr.update(0.2, [(110, 100), (410, 100), (700, 300)])
        self.assertEqual(len({i for i, _ in c}), 3)

    def test_track_expires(self):
        tr = CentroidTracker(50, 0.5)
        first = tr.update(0.0, [(0, 0)])[0][0]
        self.assertNotEqual(tr.update(2.0, [(0, 0)])[0][0], first)


if __name__ == "__main__":
    unittest.main()
