# Gait Dataset Recording Protocol (STEP 1)

This document describes how to record the raw gait dataset used by the
Human Flow Analysis project. STEP 1 covers **recording, 33-landmark
extraction, raw storage, quality control, tests and documentation only**.
Preprocessing, sequence windowing, dataset splitting, model training and
gait recognition are intentionally out of scope.

## 1. Scope and privacy

- Participants are identified only by a **pseudonymous ID** (`P01`, `P02`, ...).
  Names, initials, birth dates and other direct identifiers must never appear
  in filenames, metadata or the summary CSV.
- Each participant signs an informed consent form before the first recording.
  The consent form itself is stored outside the dataset, in a locked location.
  Its reference (for example `CONSENT-P01`) is stored in the session manifest
  through `--consent-reference`.
- Raw videos contain identifiable images. They are stored **locally only**,
  excluded from Git, and must be deleted after landmark extraction and quality
  review, or archived on an encrypted local medium. The pipeline never deletes
  a recording automatically.
- Landmark files (`.npz`) contain normalized coordinates, not images, but they
  remain pseudonymous personal data and follow the same access rules.

## 2. Identifiers

| Element | Format | Example | Meaning |
|---|---|---|---|
| Participant | `P` + 2–3 digits | `P01` | Stable pseudonymous participant ID |
| Session | `S` + 2 digits | `S01` | One recording setup/day for a participant |
| View | `LAT` or `FRT` | `LAT` | Lateral (side) or frontal camera view |
| Walk | `W` + 2–3 digits | `W01` | Walking sequence inside a session |
| Direction | `LR` or `RL` | `LR` | Left-to-right or right-to-left |

A full sequence identifier is:

```text
P01_S01_LAT_W01_LR
```

The same stem is used for the raw video, the NPZ file and the JSON metadata.
Walk identifiers are allocated automatically by scanning both the landmark and
video roots, so an existing sequence is never reused silently.

Recommended dataset composition:

- 8–10 participants in total.
- At least 6 participants kept as *known* participants for later training.
- At least 2 separate participants kept as *unknown* participants for later
  testing; they must not appear in training.
- 2–3 sessions per participant, 6–10 walks per session.
- Mix `LR` and `RL` walks so that both directions are represented.

## 3. Capture protocol

### 3.1 Setup

1. Place the camera on a tripod at roughly hip height, perpendicular to the
   walking path (lateral view, `LAT`).
2. Keep a distance of about 2–4 m so that the **whole body, including both
   feet**, stays inside the frame during the entire walk.
3. Use a plain background and even lighting; avoid back-light, mirrors and
   other people walking behind the participant.
4. Keep the camera and the walking path fixed for the whole session. Do not
   zoom, move or rotate the camera between walks of the same session.
5. Walk along a straight line, at a natural and constant pace. Do not stop,
   turn or run inside the recorded segment.
6. Keep the same footwear and, ideally, similar clothing across sessions of the
   same participant.
7. Start the walk after the countdown, enter the frame already walking, and
   leave the frame after the recording stops.

### 3.2 Session workflow

1. Verify that consent is signed and assign the participant ID.
2. Choose the session ID (`S01` for the first session, then `S02`, ...).
3. Start the recorder (see section 4) with view `LAT` and direction `LR`.
4. Record 6–10 walks. Press **SPACE** to start the countdown, walk when the
   countdown ends, and press **SPACE** again to stop early if needed. Otherwise
   recording stops automatically after `--max-seconds`.
5. Press **D** to switch direction between walks, or restart the command with
   `--direction RL`.
6. At the end of the session, press **Q**. The recorder releases the camera,
   the video writer and MediaPipe, then refreshes the summary CSV.
7. Check the printed QC status of each walk. Files are never deleted by the
   recorder, even when QC returns `reject`.

## 4. Exact PowerShell commands

Run all commands from the project root:

```powershell
cd C:\Users\GIBABYTE\datascience
```

### 4.1 Record a session

```powershell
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

Useful options:

| Option | Default | Purpose |
|---|---|---|
| `--camera` | `0` | OpenCV camera index |
| `--width`, `--height` | camera default | Requested capture resolution |
| `--fps` | `30` | Nominal FPS when the camera does not report one |
| `--max-seconds` | `8` | Automatic stop after this duration |
| `--countdown-seconds` | `3` | Delay before recording starts |
| `--visibility-threshold` | `0.5` | Minimum visibility for the validity mask |
| `--no-video` | off | Store landmarks only, no raw video |
| `--overwrite` | off | Allow replacing an existing sequence |
| `--notes` | empty | Free-text session/sequence notes |

Recorder controls:

- **SPACE**: start the countdown, or stop the current recording.
- **D**: toggle walking direction (`LR` / `RL`) when not recording.
- **Q** or **Esc**: quit and release all resources.

The raw video is written from the **original unannotated frame**. Skeleton and
information overlays are drawn only in the preview window.

### 4.2 Extract landmarks from existing videos

If a video was recorded without live landmark extraction, or must be
reprocessed:

```powershell
.\.venv\Scripts\python.exe src\dataset\extract_landmarks.py `
  --video-root data\raw\videos `
  --landmark-root data\raw\landmarks `
  --summary-path outputs\reports\dataset_recording_summary.csv
```

Optional filters and flags:

```powershell
# Only one participant, one session
.\.venv\Scripts\python.exe src\dataset\extract_landmarks.py `
  --video-root data\raw\videos `
  --landmark-root data\raw\landmarks `
  --participant P01 `
  --session S01

# Reprocess sequences whose NPZ/JSON already exist
.\.venv\Scripts\python.exe src\dataset\extract_landmarks.py --overwrite
```

Batch extraction never deletes or modifies the source video. Existing NPZ/JSON
files are skipped unless `--overwrite` is given.

## 5. Output files

```text
data/raw/
├── videos/
│   └── P01/S01/P01_S01_LAT_W01_LR.mp4     # local only, Git-excluded
└── landmarks/
    └── P01/S01/
        ├── P01_S01_LAT_W01_LR.npz          # landmarks and frame data
        ├── P01_S01_LAT_W01_LR.json         # metadata and QC
        └── session.json                    # session manifest

outputs/reports/
└── dataset_recording_summary.csv           # one row per sequence
```

Video containers: MP4 (`mp4v`) is attempted first, then AVI (`MJPG`) if the
MP4 codec is unavailable. The actual path is stored in the metadata.

### 5.1 NPZ arrays

| Array | Shape | dtype | Meaning |
|---|---|---|---|
| `landmarks` | `(T, 33, 4)` | `float32` | MediaPipe `x, y, z, visibility` per landmark, normalized coordinates |
| `mask` | `(T, 33)` | `uint8` | `1` when coordinates are finite and visibility ≥ threshold |
| `frame_valid` | `(T,)` | `uint8` | `1` when a pose is detected and both hips are valid |
| `frame_indices` | `(T,)` | `int32` | Source frame number, preserved even when detection fails |
| `timestamps` | `(T,)` | `float64` | Seconds from recording start (live) or `frame / fps` (batch) |

Rows are never dropped when pose detection fails: the frame keeps a row of
`NaN` landmarks with an all-zero mask, and its frame index and timestamp are
preserved. Coordinates are never fabricated or interpolated.

### 5.2 JSON metadata

Each sequence JSON contains:

- `schema_version`, `protocol_version`;
- `sequence_id`, `participant_id`, `session_id`, `view`, `walk_id`,
  `direction`;
- `recorded_at`, `duration_seconds`, `nominal_fps`, `measured_fps`;
- `frame_width`, `frame_height`, `n_frames`, `n_valid_frames`,
  `valid_frame_ratio`;
- `shoulder_visibility_ratio`, `hip_visibility_ratio`,
  `knee_visibility_ratio`, `ankle_visibility_ratio`, `mean_key_visibility`;
- `visibility_threshold`, `qc_status`, `warnings`, `interrupted`;
- `timestamp_source` (`perf_counter` for live, `video_fps` for batch);
- `video_path`, `landmarks_path`, `detector`, `notes`.

The session manifest (`session.json`) stores the participant/session/view,
camera settings, detector configuration, consent reference, notes, the video
retention policy and the list of recorded sequences.

## 6. Quality control

A frame is **valid** only when a pose is detected and both hips (landmarks 23
and 24) pass the visibility threshold. The other joint groups are reported
separately.

Group visibility ratios are computed over all frames: a group counts as visible
in a frame only when **both** its landmarks are valid.

| QC status | Condition |
|---|---|
| `ok` | valid-frame ratio ≥ 0.90 and no warning |
| `review` | valid-frame ratio 0.70–0.90, or any warning |
| `reject` | valid-frame ratio < 0.70, or fewer than 15 frames |

Warnings:

| Warning | Meaning |
|---|---|
| `interrupted_recording` | The recording was stopped by the user or a camera error |
| `short_sequence` | Fewer than 15 frames |
| `low_valid_frame_ratio` | Valid-frame ratio below 0.70 |
| `poor_leg_visibility` | Hips visible in ≥ 80% of frames, but knees or ankles below 50% |

QC is **informative only**. It never deletes, truncates or rewrites a sequence.
A rejected sequence stays on disk for inspection and can be re-recorded under a
new walk ID.

## 7. Verify generated files

List the generated files:

```powershell
Get-ChildItem data\raw\landmarks\P01\S01
```

Inspect the NPZ content:

```powershell
.\.venv\Scripts\python.exe -c "import numpy as np; d = np.load(r'data\raw\landmarks\P01\S01\P01_S01_LAT_W01_LR.npz'); print(sorted(d.files)); print('landmarks', d['landmarks'].shape, d['landmarks'].dtype); print('mask', d['mask'].shape, d['mask'].dtype); print('frame_valid', d['frame_valid'].shape); print('frame_indices', d['frame_indices'][:5]); print('timestamps', d['timestamps'][:5])"
```

Expected shape for a valid sequence: `landmarks (T, 33, 4)` with `T ≥ 15`,
`mask (T, 33)`, `frame_valid (T,)`, `frame_indices (T,)`, `timestamps (T,)`.

Inspect the JSON metadata:

```powershell
.\.venv\Scripts\python.exe -m json.tool data\raw\landmarks\P01\S01\P01_S01_LAT_W01_LR.json
```

Check the summary CSV:

```powershell
Import-Csv outputs\reports\dataset_recording_summary.csv | Format-Table sequence_id, n_frames, valid_frame_ratio, hip_visibility_ratio, knee_visibility_ratio, ankle_visibility_ratio, qc_status, warnings
```

Verify that a missing pose was stored as `NaN` and not fabricated:

```powershell
.\.venv\Scripts\python.exe -c "import numpy as np; d = np.load(r'data\raw\landmarks\P01\S01\P01_S01_LAT_W01_LR.npz'); nan_rows = np.isnan(d['landmarks']).all(axis=(1, 2)); print('rows without pose:', int(nan_rows.sum()), '/', len(nan_rows)); print('mask sum on those rows:', int(d['mask'][nan_rows].sum()))"
```

## 8. Tests and checks

```powershell
# Landmark extraction tests
.\.venv\Scripts\python.exe src\dataset\test_landmark_extractor.py -v

# Storage, metadata, QC and overwrite tests
.\.venv\Scripts\python.exe src\dataset\test_gait_storage.py -v

# Existing WP3 tests
.\.venv\Scripts\python.exe src\kinematics\test_motion.py -v

# Compile every module
.\.venv\Scripts\python.exe -m compileall -q src
```

## 9. Known limitations

- Live webcam behaviour must be validated manually on the recording machine;
  unit tests and headless extraction do not replace a real camera test.
- MediaPipe Pose tracks one person only. Nobody else may be visible during a
  recording.
- The lateral view is the reference view for STEP 1. `FRT` is accepted by the
  identifier format but should not be mixed with `LAT` in the same analysis.
- Visibility is MediaPipe's own estimate; it is not a physical occlusion
  measurement.
- Raw videos are excluded from Git and are not backed up by the pipeline. Their
  retention and deletion are the operator's responsibility.
- Timestamps from live recordings use `time.perf_counter()` and are relative to
  the start of each sequence, not wall-clock times.
- The video container uses the FPS reported by the camera, while the NPZ
  timestamps use the measured clock. If the camera reports an incorrect FPS,
  the video playback speed may differ slightly from the landmark timestamps;
  the NPZ timestamps remain the reference for later analysis.
