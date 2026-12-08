import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.synthetic import make_sequence
from surveillance import SurveillanceConfig, StreamAnalyzer, analyze_sequence, summarize
from visualization.heatmap import build_heatmap
from visualization.video_annotator import PersonOverlay, annotate_frame
from zones.multi_zone import Zone, VirtualLine, ZoneSet, FORBIDDEN, AUTHORIZED

ZS = ZoneSet(
    [Zone("Z1", "Zone interdite", FORBIDDEN, ((0.55, 0.2), (0.95, 0.2), (0.95, 0.95), (0.55, 0.95))),
     Zone("Z2", "Passage", AUTHORIZED, ((0.05, 0.2), (0.5, 0.2), (0.5, 0.95), (0.05, 0.95)))],
    [VirtualLine("L1", "Seuil", (0.52, 0.2), (0.52, 0.98))])


class TestOffline(unittest.TestCase):
    def test_walk_into_forbidden_zone(self):
        r = analyze_sequence(make_sequence("walk"), ZS)
        s = summarize(r)
        self.assertEqual(s["intrusions"], 1)
        self.assertEqual(s["chutes"], 0)
        self.assertEqual(set(r.labels), {"MARCHE"})
        self.assertIn("ALERTE: INTRUSION - Zone interdite", r.alert_text)
        self.assertEqual(s["comptage_lignes"]["L1"]["negatif"], 1)

    def test_fall_raises_critical_alert(self):
        r = analyze_sequence(make_sequence("fall", duration=5, fall_time=1.5), ZS)
        self.assertEqual(len(r.falls), 1)
        self.assertIn("CHUTE", r.labels)
        self.assertIn("CRITIQUE", r.alert_level)
        self.assertEqual(r.alert_text[0], "")

    def test_immobile_and_run(self):
        self.assertEqual(set(analyze_sequence(make_sequence("immobile"), ZS).labels), {"IMMOBILE"})
        r = analyze_sequence(make_sequence("run", duration=2.6), ZS)
        self.assertEqual(set(r.labels), {"COURSE"})
        self.assertTrue(any(a.startswith(("AVERTISSEMENT", "ALERTE")) for a in r.alert_text))

    def test_loitering(self):
        seq = make_sequence("immobile", duration=8)
        seq.landmarks[:, :, 0] += (0.75 - 0.4)       # place la personne dans Z1
        r = analyze_sequence(seq, ZS, SurveillanceConfig(loiter_seconds=3.0))
        self.assertTrue(any(e.event == "STATIONNEMENT" for e in r.journal))

    def test_no_detection_is_handled(self):
        seq = make_sequence("walk")
        seq.landmarks[:] = np.nan
        r = analyze_sequence(seq, ZS)
        self.assertEqual(r.monitor.intrusion_count, 0)
        self.assertEqual(summarize(r)["images_avec_hanches_valides_pct"], 0.0)

    def test_mlp_engine_requires_classifier(self):
        with self.assertRaises(ValueError):
            analyze_sequence(make_sequence("walk"), ZS, SurveillanceConfig(engine="mlp"))


class TestStream(unittest.TestCase):
    def feed(self, seq, **kw):
        an = StreamAnalyzer(seq.width, seq.height, seq.fps, ZS, **kw)
        states = [an.push(seq.landmarks[i], float(seq.timestamps[i])) for i in range(seq.n_frames)]
        return states

    def test_stream_detects_walk_intrusion_and_fall(self):
        st = self.feed(make_sequence("walk"))
        self.assertEqual(st[-1].label, "MARCHE")
        self.assertTrue(any("INTRUSION" in s.alert_text for s in st))
        st = self.feed(make_sequence("fall", duration=6, fall_time=1.5))
        self.assertTrue(any(s.alert_level == "CRITIQUE" for s in st))
        first = next(i for i, s in enumerate(st) if s.alert_level == "CRITIQUE")
        self.assertLess(first / 30.0, 3.5)
        self.assertEqual(sum(e.event == "CHUTE" for s in st for e in s.new_events), 1)

    def test_stream_fall_alert_persists_longer_than_buffer(self):
        st = self.feed(make_sequence("fall", duration=10, fall_time=1.0))
        self.assertEqual(st[-1].alert_level, "CRITIQUE")


class TestVisualization(unittest.TestCase):
    def test_annotate_modes(self):
        seq = make_sequence("walk")
        frame = np.full((seq.height, seq.width, 3), 120, np.uint8)
        info = PersonOverlay(label="MARCHE", zone_state="INTERDITE", alert_text="ALERTE: TEST", alert_level="ALERTE")
        outs = {m: annotate_frame(frame, seq.landmarks[100], info, ZS, m, ["x"]) for m in ("none", "blur", "skeleton")}
        for o in outs.values():
            self.assertEqual(o.shape, frame.shape)
        self.assertTrue((frame == 120).all())                       # entrée non modifiée
        self.assertLess(outs["skeleton"][300:400, 640:700].mean(), 120)   # fond noir
        with self.assertRaises(ValueError):
            annotate_frame(frame, None, info, ZS, "inconnu")

    def test_annotate_without_pose(self):
        frame = np.zeros((360, 640, 3), np.uint8)
        self.assertEqual(annotate_frame(frame, None, PersonOverlay(), ZS).shape, frame.shape)

    def test_heatmap(self):
        pts = np.array([[100, 100]] * 50 + [[500, 300]] * 5, float)
        hm = build_heatmap(pts, 640, 360)
        self.assertEqual(hm.shape, (360, 640, 3))
        self.assertGreater(hm[100, 100].astype(int).sum(), 0)
        self.assertEqual(build_heatmap(np.zeros((0, 2)), 64, 36).shape, (36, 64, 3))


if __name__ == "__main__":
    unittest.main()
