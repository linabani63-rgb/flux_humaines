#!/usr/bin/env python3
"""Surveillance passive d'une zone restreinte : vidéo annotée, journal, rapport.

Hors ligne (vidéo) :

    python src/run_surveillance.py data/raw/videos/test.mp4
    python src/run_surveillance.py test.mp4 --engine mlp --model models/behavior_mlp.npz
    python src/run_surveillance.py --npz data/processed/landmarks/MARCHE/clip.npz --no-video

Temps réel (webcam) :

    python src/run_surveillance.py --webcam 0

Sorties dans ``outputs/reports/surveillance/<nom>/`` :
    <nom>_annotee.mp4        vidéo annotée (boîtes, étiquettes, zones, alertes)
    journal_alertes.csv      événements horodatés
    rapport_flux.json        bilan chiffré
    carte_chaleur.png        fréquentation des zones
    rapport_flux.png         vitesse / inclinaison / comportement / zone

Une seule personne est suivie (MediaPipe Pose historique). Voir
``src/tracking/centroid_tracker.py`` pour l'extension multi-personnes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common.skeleton import load_sequence  # noqa: E402
from surveillance import (  # noqa: E402
    AnalysisResult, StreamAnalyzer, SurveillanceConfig, analyze_sequence, summarize,
)
from visualization.heatmap import build_heatmap, save_flow_figure  # noqa: E402
from visualization.video_annotator import LABEL_COLORS, PersonOverlay, annotate_frame  # noqa: E402
from zones.multi_zone import ZoneSet, load_zone_set  # noqa: E402
from zones.visibility import VisibilityMask  # noqa: E402

PROJECT_ROOT = SRC_DIR.parent


def overlay_for(result: AnalysisResult, i: int, zone_set: ZoneSet) -> PersonOverlay:
    st = result.zone_status[i]
    names = {z.zone_id: z.name for z in zone_set.zones}
    zone_name = ""
    if st is not None and st.zone_ids:
        zone_name = names.get(st.forbidden_ids[0] if st.forbidden_ids else st.zone_ids[0], "")
    conf = result.confidence[i]
    return PersonOverlay(
        label=result.labels[i],
        confidence=None if not np.isfinite(conf) else float(conf),
        speed_norm=None if not np.isfinite(result.speed_norm[i]) else float(result.speed_norm[i]),
        zone_state=st.state if st is not None else "HORS_ZONES",
        zone_name=zone_name,
        alert_text=result.alert_text[i],
        alert_level=result.alert_level[i],
    )


def write_outputs(result: AnalysisResult, zone_set: ZoneSet, out_dir: Path,
                  background: Optional[np.ndarray]) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "journal_alertes.csv", "w", encoding="utf-8-sig", newline="") as h:
        w = csv.writer(h)
        w.writerow(["temps_s", "image", "evenement", "niveau", "zone", "details"])
        for e in result.journal:
            w.writerow([f"{e.t:.2f}", e.frame, e.event, e.level, e.zone_id, e.details])

    summary = summarize(result)
    with open(out_dir / "rapport_flux.json", "w", encoding="utf-8") as h:
        json.dump(summary, h, indent=2, ensure_ascii=False)

    cv2.imwrite(str(out_dir / "carte_chaleur.png"),
                build_heatmap(result.hip_px, result.seq.width, result.seq.height, background))
    save_flow_figure(
        out_dir / "rapport_flux.png", result.t_rel, result.speed_norm, result.torso_angle,
        result.labels,
        [s.state if s is not None else "HORS_ZONES" for s in result.zone_status],
        LABEL_COLORS, f"Rapport de flux — {result.seq.source}",
    )
    return summary


def render_video(video: Path, result: AnalysisResult, zone_set: ZoneSet,
                 out_path: Path, privacy: str,
                 visibility: Optional[VisibilityMask] = None) -> None:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Impossible de rouvrir la vidéo : {video}")
    w, h = result.seq.width, result.seq.height
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             result.seq.fps, (w, h))
    entries = result.monitor.intrusion_count
    try:
        for i in range(result.seq.n_frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if visibility is not None:
                frame = visibility.apply(frame)   # les zones aveugles restent noires
            st = result.zone_status[i]
            counts = result.monitor.line_counts
            panel = [
                f"t = {result.t_rel[i]:5.1f} s",
                f"intrusions: {entries}   chutes: {len(result.falls)}",
            ] + [f"{lid}: +{c['positif']} / -{c['negatif']}" for lid, c in counts.items()]
            highlighted = list(st.forbidden_ids) if st is not None else []
            writer.write(annotate_frame(
                frame, result.seq.landmarks[i], overlay_for(result, i, zone_set),
                zone_set, privacy, panel, float(result.t_rel[i]), highlighted,
            ))
    finally:
        cap.release()
        writer.release()


def run_webcam(args, zone_set: ZoneSet, cfg: SurveillanceConfig, classifier,
               visibility: Optional[VisibilityMask] = None) -> int:
    from dataset.landmark_extractor import LandmarkExtractor
    from pose.pose_detector import create_pose_detector, detect_pose

    cap = cv2.VideoCapture(args.webcam)
    if not cap.isOpened():
        print(f"Impossible d'ouvrir la webcam {args.webcam}.")
        return 1
    ok, frame = cap.read()
    if not ok:
        print("Aucune image reçue de la webcam.")
        return 1
    h, w = frame.shape[:2]
    visibility = visibility or VisibilityMask(zone_set)
    fps_nominal = cap.get(cv2.CAP_PROP_FPS) or 30.0
    analyzer = StreamAnalyzer(w, h, fps_nominal, zone_set, cfg, classifier)
    pose, extractor = create_pose_detector(), LandmarkExtractor()
    journal = []
    t_start = time.perf_counter()
    fps_smooth = 0.0
    last = t_start
    print("Q pour quitter.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.perf_counter()
            t = now - t_start
            # Zones aveugles : l'image est noircie dès la capture, AVANT MediaPipe,
            # et sert aussi à l'affichage (rien de caché n'est jamais montré).
            frame = visibility.apply(frame)
            row = extractor.extract(detect_pose(frame, pose)).landmarks
            row = visibility.filter_landmarks(row, w, h)
            state = analyzer.push(row, t)
            journal.extend(state.new_events)
            fps_smooth = 0.9 * fps_smooth + 0.1 / max(now - last, 1e-6)
            last = now
            overlay = PersonOverlay(
                label=state.label, confidence=state.confidence, speed_norm=state.speed_norm,
                zone_state=state.zone.state if state.zone else "HORS_ZONES",
                alert_text=state.alert_text, alert_level=state.alert_level,
            )
            view = annotate_frame(frame, row, overlay, zone_set, args.privacy,
                                  [f"{fps_smooth:4.1f} fps"], t,
                                  list(state.zone.forbidden_ids) if state.zone else [])
            cv2.imshow("Surveillance passive", view)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    finally:
        pose.close()
        cap.release()
        cv2.destroyAllWindows()
    out_dir = args.output_dir / f"webcam_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "journal_alertes.csv", "w", encoding="utf-8-sig", newline="") as hdl:
        wr = csv.writer(hdl)
        wr.writerow(["temps_s", "evenement", "niveau", "zone", "details"])
        for e in journal:
            wr.writerow([f"{e.t:.2f}", e.event, e.level, e.zone_id, e.details])
    print(f"Journal : {out_dir / 'journal_alertes.csv'}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("video", nargs="?", type=Path, help="vidéo à analyser")
    p.add_argument("--npz", type=Path, help="landmarks déjà extraits (évite MediaPipe)")
    p.add_argument("--webcam", type=int, default=None, help="indice de la caméra")
    p.add_argument("--engine", choices=("rules", "mlp"), default="rules")
    p.add_argument("--model", type=Path, default=PROJECT_ROOT / "models/behavior_mlp.npz")
    p.add_argument("--zones", type=Path, default=None, help="zones.json")
    p.add_argument("--privacy", choices=("none", "blur", "skeleton"), default="none")
    p.add_argument("--loiter-seconds", type=float, default=5.0)
    p.add_argument("--output-dir", type=Path,
                   default=PROJECT_ROOT / "outputs/reports/surveillance")
    p.add_argument("--no-video", action="store_true", help="ne génère pas la vidéo annotée")
    p.add_argument("--max-frames", type=int, default=None)
    args = p.parse_args(argv)

    if args.webcam is None and args.video is None and args.npz is None:
        p.error("fournir une vidéo, --npz ou --webcam")

    zone_set = load_zone_set(args.zones)
    visibility = VisibilityMask(zone_set)
    if visibility.active:
        print(f"Masque de visibilité : {visibility.describe()}")
    cfg = SurveillanceConfig(engine=args.engine, loiter_seconds=args.loiter_seconds)
    classifier = None
    if args.engine == "mlp":
        from model.classifier import BehaviorClassifier
        if not args.model.exists():
            print(f"Modèle introuvable : {args.model}\nLancez d'abord src/model/train.py.")
            return 1
        classifier = BehaviorClassifier.load(args.model)

    if args.webcam is not None:
        return run_webcam(args, zone_set, cfg, classifier, visibility)

    background = None
    if args.npz is not None:
        seq = load_sequence(args.npz)
    else:
        from model.build_landmark_cache import extract_video
        print("Extraction de la pose (MediaPipe)...")
        seq = extract_video(args.video, args.max_frames, zone_set)
    if args.video is not None and args.video.exists():
        cap = cv2.VideoCapture(str(args.video))
        ok, first = cap.read()
        cap.release()
        background = visibility.apply(first) if ok else None   # fond de la carte de chaleur
        if ok:
            seq.width, seq.height = first.shape[1], first.shape[0]
    # Idempotent pour une vidéo (déjà filtrée à l'extraction) ; indispensable
    # pour --npz : des landmarks extraits sans masque ne doivent pas révéler ce
    # qui se passe dans une zone aveugle.
    seq.landmarks = visibility.filter_landmarks(seq.landmarks, seq.width, seq.height)

    t0 = time.perf_counter()
    result = analyze_sequence(seq, zone_set, cfg, classifier)
    print(f"Analyse : {time.perf_counter() - t0:.1f} s pour {seq.n_frames} images")

    out_dir = args.output_dir / (args.video.stem if args.video else args.npz.stem)
    summary = write_outputs(result, zone_set, out_dir, background)
    if args.video is not None and not args.no_video and args.video.exists():
        render_video(args.video, result, zone_set, out_dir / f"{args.video.stem}_annotee.mp4",
                     args.privacy, visibility)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nRésultats : {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
