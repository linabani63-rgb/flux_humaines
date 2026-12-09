"""Tests des zones aveugles / détectables (aucune caméra, aucun MediaPipe)."""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.synthetic import make_front_fall, make_sequence
from surveillance import SurveillanceConfig, analyze_sequence
from visualization.video_annotator import draw_zones
from zones.draw_zones import DrawState
from zones.multi_zone import (
    AUTHORIZED, BLIND, DETECTABLE, FORBIDDEN, ETAT_HORS,
    Zone, ZoneMonitor, ZoneSet, load_zone_set, save_zone_set,
)
from zones.visibility import HIDDEN, VISIBLE, VisibilityMask

W, H = 200, 100
LEFT = ((0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0))      # moitié gauche
RIGHT = ((0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0))     # moitié droite
CENTER = ((0.4, 0.2), (0.6, 0.2), (0.6, 0.8), (0.4, 0.8))
FULL = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))


def blind(pts=LEFT, zid="B1"):
    return Zone(zid, "Aveugle", BLIND, pts)


def detectable(pts=RIGHT, zid="D1"):
    return Zone(zid, "Detectable", DETECTABLE, pts)


class TestZoneKinds(unittest.TestCase):
    def test_json_roundtrip_keeps_the_new_types(self):
        zs = ZoneSet([blind(), detectable(), Zone("Z1", "Interdite", FORBIDDEN, CENTER)])
        with tempfile.TemporaryDirectory() as d:
            path = save_zone_set(zs, Path(d) / "z.json")
            back = load_zone_set(path)
        self.assertEqual([z.kind for z in back.zones], [BLIND, DETECTABLE, FORBIDDEN])
        self.assertEqual(len(back.blind_zones), 1)
        self.assertEqual(len(back.detectable_zones), 1)
        self.assertEqual(len(back.rule_zones), 1)

    def test_unknown_type_is_rejected(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "z.json"
            path.write_text(json.dumps({"zones": [
                {"id": "Z1", "type": "secret", "points": [
                    {"x": 0, "y": 0}, {"x": 1, "y": 0}, {"x": 1, "y": 1}]}]}))
            with self.assertRaises(ValueError):
                load_zone_set(path)

    def test_old_files_without_visibility_zones_are_unchanged(self):
        zs = ZoneSet([Zone("Z1", "I", FORBIDDEN, CENTER), Zone("Z2", "A", AUTHORIZED, LEFT)])
        self.assertFalse(zs.has_visibility_rules)
        self.assertFalse(VisibilityMask(zs).active)

    def test_blind_and_detectable_zones_raise_no_alert(self):
        zs = ZoneSet([blind(CENTER), detectable(LEFT)])
        mon = ZoneMonitor(zs, W, H)
        events = []
        for k in range(30):
            status, ev = mon.update(k * 0.1, (100.0, 50.0))      # au centre : zone aveugle
            events += ev
        self.assertEqual(events, [])
        self.assertEqual(status.state, ETAT_HORS)
        self.assertEqual(mon.intrusion_count, 0)
        self.assertEqual(mon.total_dwell_s, {})                  # aucune zone de règles

    def test_rule_zones_still_work_next_to_visibility_zones(self):
        zs = ZoneSet([blind(LEFT), Zone("Z1", "Interdite", FORBIDDEN, CENTER)])
        mon = ZoneMonitor(zs, W, H)
        kinds = []
        for k in range(10):
            kinds += [e.kind for _, e in [mon.update(k * 0.1, (100.0, 50.0))] for e in e]
        self.assertIn("INTRUSION", kinds)

    def test_annotator_draws_every_zone_type(self):
        zs = ZoneSet([blind(LEFT), detectable(RIGHT, "D1"),
                      Zone("Z1", "I", FORBIDDEN, CENTER), Zone("Z2", "A", AUTHORIZED, CENTER)])
        frame = np.full((H, W, 3), 120, np.uint8)
        draw_zones(frame, zs)                                    # ne doit pas lever d'exception


class TestMask(unittest.TestCase):
    def test_no_visibility_zone_means_everything_visible(self):
        vis = VisibilityMask(ZoneSet())
        self.assertFalse(vis.active)
        frame = np.full((H, W, 3), 200, np.uint8)
        self.assertIs(vis.apply(frame), frame)
        self.assertEqual(vis.hidden_fraction(W, H), 0.0)

    def test_blind_zone_is_black_and_the_rest_is_untouched(self):
        vis = VisibilityMask(ZoneSet([blind(LEFT)]))
        frame = np.full((H, W, 3), 200, np.uint8)
        out = vis.apply(frame)
        self.assertTrue((out[:, :99] == 0).all())                # zone aveugle : noir
        self.assertTrue((out[:, 101:] == 200).all())             # le reste : inchangé
        self.assertAlmostEqual(vis.hidden_fraction(W, H), 0.5, delta=0.02)

    def test_input_frame_is_not_modified(self):
        vis = VisibilityMask(ZoneSet([blind(LEFT)]))
        frame = np.full((H, W, 3), 200, np.uint8)
        before = frame.copy()
        vis.apply(frame)
        np.testing.assert_array_equal(frame, before)

    def test_detectable_zone_hides_everything_outside(self):
        vis = VisibilityMask(ZoneSet([detectable(RIGHT)]))
        out = vis.apply(np.full((H, W, 3), 200, np.uint8))
        self.assertTrue((out[:, :99] == 0).all())
        self.assertTrue((out[:, 101:] == 200).all())

    def test_several_detectable_zones_are_a_union(self):
        vis = VisibilityMask(ZoneSet([detectable(LEFT, "D1"), detectable(RIGHT, "D2")]))
        self.assertEqual(vis.hidden_fraction(W, H), 0.0)

    def test_blind_wins_over_detectable(self):
        vis = VisibilityMask(ZoneSet([detectable(FULL), blind(CENTER)]))
        m = vis.mask(W, H)
        self.assertEqual(m[50, 100], HIDDEN)                     # centre : aveugle
        self.assertEqual(m[50, 10], VISIBLE)                     # ailleurs : visible

    def test_blind_listed_before_detectable_still_wins(self):
        vis = VisibilityMask(ZoneSet([blind(CENTER), detectable(FULL)]))
        self.assertEqual(vis.mask(W, H)[50, 100], HIDDEN)

    def test_mask_adapts_to_any_resolution(self):
        vis = VisibilityMask(ZoneSet([blind(LEFT)]))
        for w, h in ((200, 100), (640, 480), (1280, 720)):
            frame = np.full((h, w, 3), 200, np.uint8)
            out = vis.apply(frame)
            self.assertTrue((out[:, : w // 2 - 2] == 0).all(), (w, h))
            self.assertTrue((out[:, w // 2 + 2:] == 200).all(), (w, h))

    def test_grayscale_frames_are_supported(self):
        out = VisibilityMask(ZoneSet([blind(LEFT)])).apply(np.full((H, W), 200, np.uint8))
        self.assertTrue((out[:, :99] == 0).all())

    def test_describe(self):
        self.assertIn("aveugle", VisibilityMask(ZoneSet([blind()])).describe())
        self.assertIn("détectable", VisibilityMask(ZoneSet([detectable()])).describe())


class TestLandmarkFilter(unittest.TestCase):
    @staticmethod
    def row(x, y):
        r = np.zeros((33, 4))
        r[:, 0], r[:, 1], r[:, 3] = x, y, 0.9
        return r

    def test_points_in_blind_zone_become_nan_others_kept(self):
        vis = VisibilityMask(ZoneSet([blind(LEFT)]))
        r = self.row(0.7, 0.5)
        r[0] = (0.2, 0.5, 0.0, 0.9)                              # le nez est dans la zone aveugle
        out = vis.filter_landmarks(r, W, H)
        self.assertTrue(np.isnan(out[0]).all())                  # TOUTE la ligne est supprimée
        self.assertTrue(np.isfinite(out[1:]).all())

    def test_input_is_not_modified(self):
        vis = VisibilityMask(ZoneSet([blind(LEFT)]))
        r = self.row(0.2, 0.5)
        before = r.copy()
        vis.filter_landmarks(r, W, H)
        np.testing.assert_array_equal(r, before)

    def test_works_on_whole_sequences(self):
        vis = VisibilityMask(ZoneSet([blind(LEFT)]))
        seq = np.stack([self.row(0.2, 0.5), self.row(0.8, 0.5)])
        out = vis.filter_landmarks(seq, W, H)
        self.assertTrue(np.isnan(out[0]).all())
        self.assertTrue(np.isfinite(out[1]).all())

    def test_nan_and_out_of_frame_points_are_left_alone(self):
        vis = VisibilityMask(ZoneSet([blind(LEFT)]))
        r = self.row(0.7, 0.5)
        r[3] = (np.nan, np.nan, np.nan, np.nan)
        r[4] = (-0.2, 0.5, 0.0, 0.9)                             # hors image
        r[5] = (1.3, 0.5, 0.0, 0.9)
        out = vis.filter_landmarks(r, W, H)
        np.testing.assert_array_equal(out[4], r[4])
        np.testing.assert_array_equal(out[5], r[5])

    def test_no_visibility_zone_changes_nothing(self):
        r = self.row(0.2, 0.5)
        np.testing.assert_array_equal(VisibilityMask(ZoneSet()).filter_landmarks(r, W, H), r)


class TestNothingHiddenReachesThePoseDetector(unittest.TestCase):
    """Garantie centrale : MediaPipe ne reçoit jamais un pixel d'une zone aveugle."""

    def _video(self, directory: Path, n=6, w=160, h=120) -> Path:
        path = directory / "clip.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
        for _ in range(n):
            writer.write(np.full((h, w, 3), 200, np.uint8))
        writer.release()
        return path

    def _fake_pose_module(self, seen):
        def detect_pose(frame, pose):
            seen.append(frame.copy())
            # le « modèle » devine 33 points : 11 dans la moitié gauche, 22 à droite
            marks = [SimpleNamespace(x=0.2 if i < 11 else 0.8, y=0.5, z=0.0, visibility=0.9)
                     for i in range(33)]
            return SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=marks))

        mod = types.ModuleType("pose.pose_detector")
        mod.create_pose_detector = lambda: SimpleNamespace(close=lambda: None)
        mod.detect_pose = detect_pose
        return mod

    def _run(self, zone_set):
        from model.build_landmark_cache import extract_video
        seen = []
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(sys.modules, {"pose.pose_detector": self._fake_pose_module(seen)}):
            seq = extract_video(self._video(Path(d)), zone_set=zone_set)
        return seen, seq

    def test_blind_pixels_are_black_before_pose_detection(self):
        seen, _ = self._run(ZoneSet([blind(LEFT)]))
        self.assertEqual(len(seen), 6)
        for frame in seen:
            self.assertTrue((frame[:, :78] == 0).all(), "pixels aveugles transmis au détecteur")
            self.assertGreater(frame[:, 84:].mean(), 150)        # la partie visible est intacte

    def test_everything_outside_detectable_zones_is_black(self):
        seen, _ = self._run(ZoneSet([detectable(RIGHT)]))
        for frame in seen:
            self.assertTrue((frame[:, :78] == 0).all())

    def test_points_guessed_inside_blind_zone_are_dropped(self):
        _, seq = self._run(ZoneSet([blind(LEFT)]))
        self.assertTrue(np.isnan(seq.landmarks[:, :11]).all())
        self.assertTrue(np.isfinite(seq.landmarks[:, 11:]).all())

    def test_without_zones_the_detector_sees_the_full_frame(self):
        seen, seq = self._run(ZoneSet())
        for frame in seen:
            self.assertGreater(frame.mean(), 150)
        self.assertTrue(np.isfinite(seq.landmarks).all())


class TestBehaviourWithBlindZones(unittest.TestCase):
    """Ce qui se passe dans une zone aveugle n'est ni détecté ni journalisé."""

    @staticmethod
    def _analyse(seq, zone_set):
        vis = VisibilityMask(zone_set)
        seq.landmarks = vis.filter_landmarks(seq.landmarks, seq.width, seq.height)
        return analyze_sequence(seq, zone_set, SurveillanceConfig())

    def test_fall_in_the_visible_area_is_detected(self):
        zs = ZoneSet([blind(((0.9, 0.0), (1.0, 0.0), (1.0, 1.0), (0.9, 1.0)))])
        res = self._analyse(make_sequence("fall", duration=4.0, fall_time=1.2), zs)
        self.assertEqual(len(res.falls), 1)

    def test_fall_inside_a_blind_zone_is_not_seen(self):
        zs = ZoneSet([blind(((0.0, 0.0), (0.7, 0.0), (0.7, 1.0), (0.0, 1.0)))])
        res = self._analyse(make_sequence("fall", duration=4.0, fall_time=1.2), zs)
        self.assertEqual(res.falls, [])
        self.assertTrue(np.isnan(res.hip_px).all())

    def test_fall_outside_every_detectable_zone_is_not_seen(self):
        zs = ZoneSet([detectable(((0.8, 0.0), (1.0, 0.0), (1.0, 1.0), (0.8, 1.0)))])
        res = self._analyse(make_sequence("fall", duration=4.0, fall_time=1.2), zs)
        self.assertEqual(res.falls, [])

    def test_frontal_fall_is_seen_in_a_detectable_zone_and_not_in_a_blind_one(self):
        seq_ok = make_front_fall()
        self.assertEqual(len(self._analyse(seq_ok, ZoneSet([detectable(FULL)])).falls), 1)
        seq_hidden = make_front_fall()
        centre = ((0.3, 0.0), (0.7, 0.0), (0.7, 1.0), (0.3, 1.0))
        self.assertEqual(self._analyse(seq_hidden, ZoneSet([blind(centre)])).falls, [])

    def test_no_intrusion_is_logged_for_someone_in_a_blind_zone(self):
        # La personne marche dans la moitié gauche ; une zone interdite y est
        # dessinée MAIS recouverte par une zone aveugle : rien ne doit être vu.
        forbidden = Zone("Z1", "Interdite", FORBIDDEN, LEFT)
        zs = ZoneSet([forbidden, blind(LEFT)])
        res = self._analyse(make_sequence("walk", duration=4.0), zs)
        self.assertEqual(res.monitor.intrusion_count, 0)
        self.assertEqual([e for e in res.journal if e.event == "INTRUSION"], [])

    def test_intrusion_is_logged_when_the_zone_is_visible(self):
        forbidden = Zone("Z1", "Interdite", FORBIDDEN, LEFT)
        res = self._analyse(make_sequence("walk", duration=4.0), ZoneSet([forbidden]))
        self.assertGreaterEqual(res.monitor.intrusion_count, 1)


class TestDrawState(unittest.TestCase):
    def _poly(self, st, kind, shift=0.0):
        for x, y in ((0.1 + shift, 0.1), (0.3 + shift, 0.1), (0.3 + shift, 0.3)):
            st.add_point(x, y)
        return st.finish_zone(kind)

    def test_each_kind_gets_its_own_id_prefix_and_name(self):
        st = DrawState()
        z = {k: self._poly(st, k) for k in (FORBIDDEN, BLIND, DETECTABLE)}
        self.assertEqual(z[FORBIDDEN].zone_id, "Z1")
        self.assertEqual(z[BLIND].zone_id, "B1")
        self.assertEqual(z[DETECTABLE].zone_id, "D1")
        self.assertEqual(z[BLIND].kind, BLIND)
        self.assertIn("aveugle", z[BLIND].name)

    def test_ids_stay_unique_after_deleting_a_zone(self):
        st = DrawState()
        self._poly(st, BLIND); self._poly(st, BLIND); self._poly(st, BLIND)
        st.zones.pop(0)                                          # supprime B1
        new = self._poly(st, BLIND)
        ids = [z.zone_id for z in st.zones]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(new.zone_id, "B1")

    def test_polygon_needs_three_points(self):
        st = DrawState()
        st.add_point(0.1, 0.1); st.add_point(0.2, 0.2)
        self.assertIsNone(st.finish_zone(BLIND))
        self.assertEqual(len(st.current), 2)

    def test_undo_and_delete_last_zone(self):
        st = DrawState()
        st.add_point(0.1, 0.1); st.add_point(0.2, 0.2)
        st.undo_point()
        self.assertEqual(len(st.current), 1)
        st.current = []
        self._poly(st, BLIND); self._poly(st, DETECTABLE, 0.4)
        self.assertEqual(st.delete_last_zone().kind, DETECTABLE)
        self.assertEqual(len(st.zones), 1)
        self.assertIsNone(DrawState().delete_last_zone())

    def test_line_mode_makes_a_line_after_two_clicks_and_blocks_zones(self):
        st = DrawState()
        st.toggle_line_mode()
        st.add_point(0.1, 0.1); st.add_point(0.9, 0.1)
        self.assertEqual(len(st.lines), 1)
        self.assertEqual(st.current, [])
        st.add_point(0.1, 0.1); st.add_point(0.2, 0.2); st.add_point(0.3, 0.3)
        self.assertIsNone(st.finish_zone(BLIND))

    def test_resume_from_an_existing_file_and_save(self):
        st = DrawState()
        self._poly(st, DETECTABLE)
        with tempfile.TemporaryDirectory() as d:
            path = save_zone_set(st.zone_set(), Path(d) / "z.json")
            again = DrawState.from_zone_set(load_zone_set(path))
            self._poly(again, BLIND, 0.5)
            self.assertEqual([z.zone_id for z in again.zones], ["D1", "B1"])


if __name__ == "__main__":
    unittest.main()
