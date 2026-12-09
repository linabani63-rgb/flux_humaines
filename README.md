# Human Flow Analysis

Real-time human flow analysis from a webcam, built with **Python**, **OpenCV** and **MediaPipe**.

The application detects a person's pose, tracks the center of the hips, checks whether the person is inside a restricted polygon, and computes motion kinematics (position, trajectory, velocity, acceleration, direction, smoothed velocity and restricted-zone dwell time).

## Features

### WP1 - Pose detection
- MediaPipe Pose skeleton overlay.
- Hip center computed from landmarks 23 and 24.
- A hip center is only accepted when both hips have a visibility of at least 0.5.

### WP2 - Restricted zone
- Polygon loaded from `data/zones/restricted_zone.json`.
- Coordinates are normalized between 0 and 1 and converted to the current webcam resolution.
- Point-in-polygon detection with `cv2.pointPolygonTest`.
- Zone overlay and `AUTHORIZED` / `INTRUSION DETECTED!` status.

### WP3 - Kinematic analysis
- Hip trajectory in pixel coordinates, bounded to 60 points.
- Instantaneous velocity in px/s.
- Optional physical velocity in m/s (only when calibrated).
- Acceleration in px/s².
- Movement direction: `UP`, `DOWN`, `LEFT`, `RIGHT`, `STATIONARY`.
- Moving-average velocity over the last 5 measurements.
- Continuous dwell time inside the restricted zone.
- Detection-gap handling to avoid unrealistic speeds after an occlusion.
- CSV report written to `outputs/reports/kinematics_log.csv`.

### STEP 1 - Gait dataset recording
- Interactive webcam recorder for lateral-view walking sequences.
- All 33 MediaPipe landmarks stored as normalized `x, y, z, visibility`.
- Missing poses stored as `NaN` with a zero mask; frame indices and timestamps
  are preserved even when detection fails.
- Raw unannotated videos saved locally and excluded from Git; overlays are
  drawn only in the preview window.
- Atomic NPZ/JSON storage, per-session manifests and a recording summary CSV.
- Quality control per sequence: valid-frame ratio, shoulder/hip/knee/ankle
  visibility ratios and warnings, without deleting any data.
- Batch extraction from existing videos with the same detector and extractor.

## Project structure

```text
datascience/
├── data/
│   ├── zones/
│   │   └── restricted_zone.json
│   └── raw/                        # local only, Git-excluded
│       ├── videos/                 # raw gait videos
│       └── landmarks/              # NPZ + JSON per sequence
├── docs/
│   └── dataset_protocol.md         # STEP 1 recording protocol
├── outputs/
│   └── reports/
│       ├── kinematics_log.csv      # generated at runtime
│       └── dataset_recording_summary.csv
├── src/
│   ├── main.py                     # application and visualization
│   ├── pose/
│   │   └── pose_detector.py        # MediaPipe pose extraction
│   ├── zones/
│   │   └── zone_manager.py         # restricted polygon management
│   ├── kinematics/
│   │   ├── motion_analyzer.py      # WP3 calculations
│   │   └── test_motion.py          # unit tests
│   └── dataset/
│       ├── landmark_extractor.py   # 33-landmark conversion
│       ├── gait_storage.py         # storage, metadata and QC
│       ├── record_gait.py          # live webcam recorder
│       ├── extract_landmarks.py    # batch extraction from videos
│       ├── test_landmark_extractor.py
│       └── test_gait_storage.py
├── models/
├── notebooks/
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.11.9
- A webcam
- Packages listed in `requirements.txt` (OpenCV, MediaPipe, NumPy, TensorFlow, Pandas, Matplotlib, Scikit-learn)

Installation:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the application

From the project root:

```powershell
.\.venv\Scripts\python.exe src\main.py
```

or, once the virtual environment is activated:

```powershell
python src\main.py
```

Press **Q** in the video window to stop the application.

At startup the application:

1. Opens the webcam.
2. Loads the normalized restricted polygon.
3. Starts MediaPipe Pose and the kinematics analyzer.
4. Creates (overwrites) `outputs/reports/kinematics_log.csv`.
5. Displays the skeleton, the zone, the trajectory and the kinematics overlay.

### On-screen information

- `Pos`: hip center in pixels.
- `V inst`: instantaneous velocity in px/s.
- `V avg`: moving-average velocity in px/s.
- `V phys`: physical velocity in m/s, or `N/A (not calibrated)`.
- `Accel`: acceleration in px/s².
- `Dir`: movement direction.
- `Dwell in zone`: time spent inside the restricted zone.

Status colors:

- Green: `AUTHORIZED`.
- Red: `INTRUSION DETECTED!`.
- Orange: `NO PERSON DETECTED`.

## Calculation details

### Position and distance

Normalized hip coordinates `(x_norm, y_norm)` are converted to pixels:

```text
x_pixel = x_norm * frame_width
y_pixel = y_norm * frame_height
```

The displacement between two consecutive valid samples is:

```text
distance_px = sqrt(dx² + dy²)
```

### Velocity

Elapsed time is measured with `time.perf_counter()` (monotonic clock), not with the wall clock:

```text
velocity_px_s = distance_px / elapsed_time
```

The first sample after startup, after a long detection gap, or after an invalid timestamp has no velocity (`N/A`). A zero or negative elapsed time is rejected to avoid division by zero.

### Acceleration

```text
acceleration_px_s2 = (velocity_current - velocity_previous) / elapsed_time
```

The first valid velocity produces no acceleration (`N/A`). Acceleration is derived from the speed magnitude; a sharp change of direction can therefore produce a large value.

### Direction

A displacement smaller than or equal to **5 px** is classified as `STATIONARY` to reject MediaPipe landmark jitter. Otherwise the dominant axis decides:

- `RIGHT` / `LEFT` for `dx`;
- `DOWN` / `UP` for `dy`.

Note that in image coordinates, `y` increases downwards.

### Moving average

The last **5** instantaneous velocities are stored in a bounded queue. The displayed average is their arithmetic mean. The window is cleared after a long detection gap so that stale measurements do not pollute the smoothed value.

### Dwell time

Dwell time measures **continuous restricted-zone presence only**, not the total session duration:

- entering the zone records the entry timestamp;
- while the hip center remains inside, dwell time is `now - entry_time`;
- leaving the zone resets the timer to 0;
- re-entering starts a new timer at 0.

## Detection loss and timeout

A configurable timeout (`DETECTION_GAP_TIMEOUT_S`, default **2 seconds**) protects the measurements:

- If two valid hip samples are more than 2 seconds apart, velocity and acceleration are **not** computed across the gap. The first new sample has `N/A` kinematics and becomes the new reference.
- The moving-average window is cleared to avoid mixing pre-gap and post-gap speeds.
- The current restricted-zone occupancy is invalidated. If the person is detected inside the zone again, dwell time restarts at 0.
- The trajectory history and the CSV history are **preserved**; the drawn trajectory is split at the gap instead of drawing a straight line across it.
- Gaps shorter than the timeout are treated as temporary tracking jitter and the calculation continues normally.

When no valid pose is available, no CSV row is written and the overlay shows `No valid pose - kinematics paused`. Dwell time never accumulates while the pose is unavailable.

## Physical speed calibration

Physical speed is **never invented**. Set the calibration constant at the top of `src/main.py`:

```python
PIXELS_PER_METER = None   # e.g. 250.0 when 250 px represent 1 metre
```

To calibrate:

1. Place an object of known length (for example a 1 m board) at the same distance from the camera as the person.
2. Measure its width in pixels in the video frame.
3. Compute `pixels_per_meter = width_px / real_width_m`.
4. Set `PIXELS_PER_METER` to that value and restart the application.

Then:

```text
velocity_m_s = velocity_px_s / pixels_per_meter
```

If `PIXELS_PER_METER` is `None`, the overlay shows `N/A (not calibrated)` and the `velocity_m_s` column stays empty. Calibration assumes a constant depth and scale; perspective distortion makes it approximate.

## CSV output

The file `outputs/reports/kinematics_log.csv` is **overwritten at each application launch** (UTF-8, comma-separated). Only valid hip measurements are logged.

| Column | Description |
|---|---|
| `timestamp` | Wall-clock time, ISO 8601 with milliseconds |
| `x_pixel` | Hip center X in pixels |
| `y_pixel` | Hip center Y in pixels |
| `x_normalized` | Hip center X normalized (0-1) |
| `y_normalized` | Hip center Y normalized (0-1) |
| `distance_px` | Displacement since the previous valid sample |
| `velocity_px_s` | Instantaneous velocity in px/s |
| `velocity_m_s` | Physical velocity in m/s (empty without calibration) |
| `acceleration_px_s2` | Acceleration in px/s² |
| `direction` | `UP`, `DOWN`, `LEFT`, `RIGHT` or `STATIONARY` |
| `average_velocity_px_s` | Moving-average velocity in px/s |
| `inside_zone` | `True` or `False` |
| `dwell_time_seconds` | Continuous time inside the zone |

Empty cells mean that the value is unavailable (first sample, invalid timestamp or missing calibration). The CSV is flushed periodically and closed properly when the application exits.

## Gait dataset recording (STEP 1)

STEP 1 builds the raw dataset used by a future gait-recognition pipeline. It
only records, extracts landmarks, stores files and reports quality. No
preprocessing, windowing, splitting, training or recognition is implemented.

The full capture protocol, consent rules and verification commands are in
[`docs/dataset_protocol.md`](docs/dataset_protocol.md).

### Recording protocol summary

- Fixed lateral camera view (`LAT`), camera at hip height, perpendicular to the
  walking path, 2–4 m away, whole body and feet visible.
- Participant ID: `P01`, `P02`, ... (pseudonymous, no names).
- Session ID: `S01`, `S02`, ... for each recording day/setup.
- Walk ID: `W01`, `W02`, ... allocated automatically per session and view.
- Direction: `LR` (left-to-right) or `RL` (right-to-left).
- Target: 8–10 participants, 2–3 sessions each, 6–10 walks per session, with at
  least 6 known participants and separate unknown participants for later tests.
- Sequence naming: `P01_S01_LAT_W01_LR`.

### Record a session

```powershell
cd C:\Users\GIBABYTE\datascience

.\.venv\Scripts\python.exe src\dataset\record_gait.py `
  --participant P01 `
  --session S01 `
  --view LAT `
  --direction LR `
  --camera 0 `
  --width 1280 `
  --height 720 `
  --max-seconds 8 `
  --countdown-seconds 3 `
  --consent-reference CONSENT-P01
```

Recorder controls: **SPACE** starts the countdown or stops the current
recording, **D** toggles the walking direction, **Q**/`Esc` quits. The raw video
is written from the original unannotated frame; the skeleton overlay exists only
in the preview window. Existing sequences are never overwritten unless
`--overwrite` is explicitly passed. Camera, video writer and MediaPipe are
released in a `finally` block, including on `Ctrl+C`.

### Extract landmarks from existing videos

```powershell
.\.venv\Scripts\python.exe src\dataset\extract_landmarks.py `
  --video-root data\raw\videos `
  --landmark-root data\raw\landmarks `
  --summary-path outputs\reports\dataset_recording_summary.csv
```

Optional filters: `--participant P01`, `--session S01`; use `--overwrite` to
reprocess existing sequences. The source video is never modified or deleted.

### Stored files

```text
data/raw/videos/P01/S01/P01_S01_LAT_W01_LR.mp4      # local only
data/raw/landmarks/P01/S01/P01_S01_LAT_W01_LR.npz   # landmarks
data/raw/landmarks/P01/S01/P01_S01_LAT_W01_LR.json  # metadata + QC
data/raw/landmarks/P01/S01/session.json             # session manifest
outputs/reports/dataset_recording_summary.csv       # one row per sequence
```

The NPZ file contains:

| Array | Shape | dtype | Meaning |
|---|---|---|---|
| `landmarks` | `(T, 33, 4)` | `float32` | Normalized `x, y, z, visibility` per landmark |
| `mask` | `(T, 33)` | `uint8` | `1` when coordinates are finite and visibility ≥ threshold |
| `frame_valid` | `(T,)` | `uint8` | `1` when a pose is detected and both hips are valid |
| `frame_indices` | `(T,)` | `int32` | Source frame number, kept when detection fails |
| `timestamps` | `(T,)` | `float64` | Seconds from sequence start |

Missing poses produce a row of `NaN` with an all-zero mask; rows are never
dropped and coordinates are never fabricated. The JSON file stores identifiers,
timing, frame size, per-group visibility ratios, QC status, warnings, paths and
the detector configuration. NPZ and JSON are written through temporary files and
atomically moved into place.

### Quality control

- A frame is valid when a pose is detected and both hips (landmarks 23/24) pass
  the visibility threshold (default `0.5`).
- Shoulder, hip, knee and ankle visibility ratios are reported separately.
- `ok`: valid-frame ratio ≥ 0.90 and no warning.
- `review`: ratio 0.70–0.90, or any warning.
- `reject`: ratio < 0.70 or fewer than 15 frames.
- `poor_leg_visibility` warns when hips are visible in ≥ 80% of frames but
  knees or ankles fall below 50%.
- QC never deletes or rewrites a sequence.

### Privacy and video retention

Raw videos contain identifiable images. They are excluded from Git, kept
locally, and must be deleted after landmark extraction and QC review or archived
on an encrypted medium. The pipeline never deletes a recording automatically.
Consent forms are stored outside the dataset and referenced in the session
manifest by a pseudonymous code.

## Tests

The unit tests use `unittest` (no additional dependency) and simulated positions/timestamps.

From the project root:

```powershell
# WP3 kinematics
.\.venv\Scripts\python.exe src\kinematics\test_motion.py -v

# STEP 1 landmark extraction
.\.venv\Scripts\python.exe src\dataset\test_landmark_extractor.py -v

# STEP 1 storage, metadata, QC and overwrite protection
.\.venv\Scripts\python.exe src\dataset\test_gait_storage.py -v

# Compile every module
.\.venv\Scripts\python.exe -m compileall -q src
```

Or from `src/`:

```powershell
cd src
..\.venv\Scripts\python.exe -m unittest kinematics.test_motion -v
..\.venv\Scripts\python.exe -m unittest dataset.test_landmark_extractor dataset.test_gait_storage -v
```

The WP3 suite covers initial position, right/left movement, stationary detection, acceleration, moving average, zone entry/exit, dwell reset and re-entry, invalid timestamps, calibration, bounded trajectory, long detection gaps, dwell invalidation after detection loss, and trajectory segmentation.

The STEP 1 suites cover missing poses stored as `NaN`, low visibility masking, incorrect landmark counts, group visibility reporting, NPZ/JSON round-trips, metadata fields, overwrite protection, Windows paths with spaces, session manifests, summary CSV generation and QC thresholds.

## Known limitations

- Live webcam operation cannot be validated in a headless environment; the unit tests and import checks do not replace a real camera test.
- MediaPipe Pose tracks a single person; multi-person flow analysis is not implemented.
- Hip visibility below 0.5 is ignored, so occlusions pause the kinematics.
- Acceleration is computed from speed magnitude, not from a signed velocity vector.
- Physical speed depends on a manual, scene-specific calibration and assumes constant depth.
- The restricted polygon is computed for the initial webcam resolution. Changing resolution during a run is not supported.
- A detection gap shorter than 2 seconds is assumed to be continuous presence; a person who leaves and returns within that window can slightly overestimate dwell time.
- The CSV is overwritten on each launch to avoid mixing sessions; copy or rename it to keep a dataset.

STEP 1 limitations:

- Live webcam recording must be validated manually on the recording machine; headless tests and batch extraction do not replace a real camera test.
- MediaPipe Pose tracks a single person; nobody else may be visible during a gait recording.
- The lateral view (`LAT`) is the reference view. `FRT` is accepted by the identifier format but is not part of the STEP 1 protocol.
- MediaPipe visibility is an estimate, not a physical occlusion measurement.
- Raw videos are excluded from Git and are not backed up by the pipeline; retention and deletion are the operator's responsibility.
- Live sequence timestamps use `time.perf_counter()` and are relative to each sequence start, not wall-clock times.
- The video container uses the camera-reported FPS while NPZ timestamps use the measured clock; if the reported FPS is wrong, playback speed and landmark timestamps can differ slightly.
- No preprocessing, windowing, dataset splitting, training or recognition is implemented yet.


---

# Phase 2 — Surveillance passive complète (Projet 2)

Le cahier des charges précisé est dans [`docs/CAHIER_DES_CHARGES.md`](docs/CAHIER_DES_CHARGES.md) ; un guide
pas à pas pour comprendre et exécuter chaque étape est dans [`docs/GUIDE_DEBUTANT.md`](docs/GUIDE_DEBUTANT.md).

## Ce qui a été ajouté

| Domaine | Module | Rôle |
|---|---|---|
| Zones multiples | `src/zones/multi_zone.py`, `draw_zones.py`, `data/zones/zones.json` | zones interdites/autorisées, intrusion, stationnement, lignes virtuelles |
| Zones aveugles / détectables | `src/zones/visibility.py` | masque noir appliqué **avant** MediaPipe ; articulations devinées en zone aveugle supprimées |
| Chute | `src/events/fall_detector.py` | bascule rapide + descente des hanches + maintien au sol ; chute vers la caméra ; filtre « ramasser un objet » |
| MLP from scratch | `src/model/mlp.py`, `sequences.py`, `train.py`, `evaluate.py` | séquences de 30 images → IMMOBILE / MARCHE / COURSE / CHUTE |
| Cache de landmarks | `src/model/build_landmark_cache.py` | extraction MediaPipe une seule fois |
| Cœur | `src/surveillance.py` | analyse hors ligne + analyse image par image (webcam) |
| Sortie | `src/run_surveillance.py`, `visualization/` | vidéo annotée, journal CSV, carte de chaleur, rapport de flux |
| Extension | `src/tracking/centroid_tracker.py` | suivi multi-personnes (non branché) |

## Commandes

```powershell
pip install -r requirements-core.txt
python run_all_tests.py                                   # 164 tests
python src/zones/draw_zones.py ma_video.mp4               # dessiner les zones
python src/run_surveillance.py ma_video.mp4               # analyse par règles
python src/model/build_landmark_cache.py --video-root data/raw/videos/external_dataset
python src/model/train.py
python src/model/evaluate.py
python src/run_surveillance.py ma_video.mp4 --engine mlp
python src/run_surveillance.py --webcam 0
```

## Chute et zones aveugles (mise à jour)

### Détection de chute

- **Chute vers / à l'opposé de la caméra** : l'angle 2D du tronc reste proche de 0° dans ce cas. Le détecteur mesure
  aussi l'*écrasement vertical* du tronc (distance verticale hanches-épaules / longueur debout récente) : sous 0,35 la
  personne est considérée couchée (`FallConfig.use_collapse_cue`, `collapse_ratio_max`).
- **Moins de fausses alertes** : les hanches doivent finir près de la hauteur des chevilles
  (`max_lying_leg_ratio`). Se pencher très bas pour ramasser un objet n'est plus une chute. Test ignoré si les chevilles
  ne sont pas visibles ; `None` le désactive.
- **Mode webcam** : l'alerte reste active tant que la personne n'a pas retrouvé sa hauteur debout (avant, une chute vers
  la caméra s'éteignait aussitôt car l'angle 2D restait faible).
- Tests : `python run_all_tests.py`. Ils utilisent des squelettes **synthétiques** ; les seuils doivent être validés sur
  vos vidéos annotées (`data/annotations/fall_intervals.csv`).

### Zones aveugles et détectables

Quatre types de zones dans `zones.json` : `forbidden`, `authorized` (alertes), `blind`, `detectable` (visibilité).

- `blind` : le logiciel n'y voit rien. Les pixels sont mis à zéro avant MediaPipe, l'écran et la vidéo annotée ;
  les articulations que MediaPipe devine malgré tout dans la zone sont supprimées.
- `detectable` : dès qu'il en existe au moins une, tout ce qui est en dehors est aveugle.
- Une zone aveugle prime sur une zone détectable qui la recouvre.
- Une chute ou une intrusion dans une zone aveugle n'est **pas** détectée (c'est le but).

```
python src/zones/draw_zones.py ma_video.mp4            # F interdite, A autorisée, B aveugle, D détectable
python src/zones/draw_zones.py ma_video.mp4 --load     # reprendre zones.json ; M = aperçu de ce que le logiciel voit
python src/run_surveillance.py ma_video.mp4 --zones data/zones/zones_exemple_aveugle.json
```

Le masque s'applique à `run_surveillance.py` (vidéo, `--npz`, webcam) et à `build_landmark_cache.extract_video`.
Les anciens outils `main.py`, `analyze_video.py` et `dataset/` ne lisent pas `zones.json` et ne sont pas concernés.

## Limites connues (Phase 2)

* Les tests automatiques utilisent des **squelettes synthétiques** : ils valident la logique, pas la performance
  sur vos vidéos. Les scores réels viennent de `evaluate.py` après entraînement sur le vrai jeu de données.
* Une seule personne suivie ; chute mesurée en 2D (la chute vers la caméra est détectée par l'écrasement du tronc, à valider sur vidéos réelles).
* `draw_zones.py` et la webcam sont des interfaces graphiques : à tester à la main.
* Étiquettes issues des dossiers ; clips voisins d'un même enregistrement → scores de test optimistes.
"# flux_humaines" 
