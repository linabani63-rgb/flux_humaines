#!/usr/bin/env python3
"""Extrait les landmarks MediaPipe de chaque vidéo du dataset et les met en cache.

Une seule extraction par vidéo (la partie lente) ; l'entraînement, l'évaluation
et le calibrage rejouent ensuite le cache sans relancer MediaPipe.

    python src/model/build_landmark_cache.py ^
        --video-root data/raw/videos/external_dataset ^
        --audit-csv outputs/reports/dataset_audit/dataset_audit.csv

Sortie : ``data/processed/landmarks/<CLASSE>/<nom>.npz`` et ``index.csv``
(dossier exclu de Git). Les vidéos brutes ne sont jamais modifiées.

Par défaut seules les vidéos ``statut_qualite = ok`` sont retenues, et le
dossier ``immobile/moi_IMG_9785`` est écarté : le rapport de calibrage a montré
qu'on y voit une personne qui marche (étiquette erronée).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common.skeleton import LandmarkSequence, save_sequence  # noqa: E402
from model.sequences import IndexRow, assign_split, write_index  # noqa: E402

PROJECT_ROOT = SRC_DIR.parent
TARGET_CLASSES = ("MARCHE", "COURSE", "IMMOBILE", "CHUTE")
DEFAULT_EXCLUDE = ("immobile/moi_IMG_9785",)


def extract_video(
    video_path: Path,
    max_frames: Optional[int] = None,
    zone_set=None,
) -> LandmarkSequence:
    """Passe une vidéo dans MediaPipe Pose et retourne ses landmarks.

    Si ``zone_set`` contient des zones aveugles / détectables, les zones cachées
    sont noircies **avant** MediaPipe et les articulations que MediaPipe devine
    dans ces zones sont supprimées (voir ``zones/visibility.py``).
    """

    from zones.visibility import VisibilityMask

    visibility = VisibilityMask(zone_set) if zone_set is not None else None

    from dataset.landmark_extractor import LandmarkExtractor
    from pose.pose_detector import create_pose_detector, detect_pose

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la vidéo : {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = float(fps) if fps and math.isfinite(fps) and fps > 0 else 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    pose = create_pose_detector()
    extractor = LandmarkExtractor()
    rows: List[np.ndarray] = []
    try:
        while max_frames is None or len(rows) < max_frames:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            if width <= 0 or height <= 0:
                height, width = frame.shape[:2]
            if visibility is not None and visibility.active:
                frame = visibility.apply(frame)            # AVANT la détection
            row = extractor.extract(detect_pose(frame, pose)).landmarks
            if visibility is not None and visibility.active:
                row = visibility.filter_landmarks(row, width, height)
            rows.append(row)
    finally:
        pose.close()
        capture.release()
    if not rows:
        raise RuntimeError(f"Aucune image lue : {video_path}")
    return LandmarkSequence(
        landmarks=np.stack(rows),
        timestamps=np.arange(len(rows)) / fps,
        fps=fps,
        width=width,
        height=height,
        source=video_path.name,
    )


def select_rows(
    audit_csv: Path,
    include_review: bool,
    include_handwaving: bool,
    exclude: Sequence[str],
) -> List[dict]:
    wanted = list(TARGET_CLASSES) + (["HANDWAVING"] if include_handwaving else [])
    statuses = {"ok"} | ({"a_verifier"} if include_review else set())
    selected: List[dict] = []
    skipped_excluded = 0
    with open(audit_csv, "r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["classe_attendue"] not in wanted:
                continue
            if row["statut_qualite"] not in statuses:
                continue
            rel = row["chemin_relatif"].replace("\\", "/")
            if any(rel.startswith(pattern) for pattern in exclude):
                skipped_excluded += 1
                continue
            selected.append(row)
    if skipped_excluded:
        print(f"[info] {skipped_excluded} vidéo(s) écartée(s) par --exclude {list(exclude)}")
    return selected


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--audit-csv", type=Path,
                        default=PROJECT_ROOT / "outputs/reports/dataset_audit/dataset_audit.csv")
    parser.add_argument("--cache-dir", type=Path,
                        default=PROJECT_ROOT / "data/processed/landmarks")
    parser.add_argument("--include-review", action="store_true",
                        help="inclut aussi les vidéos « à vérifier ».")
    parser.add_argument("--include-handwaving", action="store_true",
                        help="inclut HANDWAVING (exemples négatifs, classe AUTRE).")
    parser.add_argument("--exclude", nargs="*", default=list(DEFAULT_EXCLUDE),
                        help="préfixes de chemins relatifs à écarter.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args(argv)

    rows = select_rows(args.audit_csv, args.include_review, args.include_handwaving, args.exclude)
    if not rows:
        print("Aucune vidéo sélectionnée.")
        return 1

    index: List[IndexRow] = []
    failures = 0
    for n, row in enumerate(rows, 1):
        rel = Path(row["chemin_relatif"].replace("\\", "/"))
        video = args.video_root / rel
        cls = row["classe_attendue"]
        stem = video.stem
        npz = args.cache_dir / cls / f"{stem}.npz"
        print(f"[{n}/{len(rows)}] {cls:10s} {rel}", end=" ... ", flush=True)
        try:
            if args.overwrite or not npz.exists():
                save_sequence(npz, extract_video(video, args.max_frames))
                print("extrait")
            else:
                print("cache")
        except Exception as exc:  # une vidéo cassée ne doit pas tout arrêter
            failures += 1
            print(f"ÉCHEC ({exc})")
            continue
        index.append(IndexRow(npz, cls, stem, assign_split(stem, cls), row["statut_qualite"]))

    index_path = args.cache_dir / "index.csv"
    write_index(index, index_path)
    print(f"\nIndex : {index_path} ({len(index)} vidéos, {failures} échec(s))")
    return 0 if index else 1


if __name__ == "__main__":
    raise SystemExit(main())
