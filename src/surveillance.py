"""Cœur du système : analyse d'une séquence de squelettes → comportements, zones, alertes.

Deux chemins partagent les mêmes briques (règles, MLP, détecteur de chute,
zones) :

* ``analyze_sequence`` : analyse **hors ligne** d'une vidéo entière (segments
  lissés avec le futur, meilleure qualité) ;
* ``StreamAnalyzer``   : analyse **image par image** pour la webcam, sur une
  mémoire tampon glissante (décision causale, latence d'environ 0,5 s).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from behavior.replay import label_at, replay_rules
from common.skeleton import (
    LandmarkSequence, frame_midpoints, torso_length_and_angle,
)
from events.event_detector import COURSE, INCONNU
from events.fall_detector import FallConfig, FallEvent, detect_falls, fall_mask
from zones.multi_zone import (
    ETAT_HORS, ETAT_INTERDIT, ZoneMonitor, ZoneSet, ZoneStatus,
)

CHUTE = "CHUTE"
LEVELS = ("INFO", "AVERTISSEMENT", "ALERTE", "CRITIQUE")


@dataclass
class SurveillanceConfig:
    engine: str = "rules"                    # "rules" ou "mlp"
    loiter_seconds: float = 5.0
    enter_debounce_s: float = 0.2
    gap_timeout_s: float = 2.0
    fall: FallConfig = field(default_factory=FallConfig)
    run_is_alert_in_forbidden: bool = True

    def __post_init__(self) -> None:
        if self.engine not in ("rules", "mlp"):
            raise ValueError("engine doit valoir 'rules' ou 'mlp'")


@dataclass
class JournalEntry:
    t: float
    frame: int
    event: str
    level: str
    zone_id: str = ""
    details: str = ""


@dataclass
class AnalysisResult:
    seq: LandmarkSequence
    t_rel: np.ndarray
    hip_px: np.ndarray            # (T, 2) NaN si invalide
    torso_angle: np.ndarray
    speed_norm: np.ndarray        # longueurs de tronc / s
    labels: List[str]
    confidence: np.ndarray        # NaN si indisponible
    zone_status: List[Optional[ZoneStatus]]
    alert_text: List[str]
    alert_level: List[str]
    journal: List[JournalEntry]
    falls: List[FallEvent]
    monitor: ZoneMonitor
    segments: List[Tuple[float, float, str, float]]


def _smooth_nan(values: np.ndarray, k: int = 5) -> np.ndarray:
    out = np.full_like(values, np.nan)
    half = k // 2
    for i in range(len(values)):
        w = values[max(0, i - half): i + half + 1]
        w = w[np.isfinite(w)]
        if w.size:
            out[i] = w.mean()
    return out


def frame_speed(hip: np.ndarray, t: np.ndarray, ref_torso: float) -> np.ndarray:
    """Vitesse du centre des hanches en longueurs de tronc par seconde."""

    speed = np.full(len(t), np.nan)
    if not np.isfinite(ref_torso) or ref_torso <= 0:
        return speed
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        if dt > 0 and np.isfinite(hip[i]).all() and np.isfinite(hip[i - 1]).all():
            speed[i] = float(np.hypot(*(hip[i] - hip[i - 1])) / dt / ref_torso)
    return _smooth_nan(speed, 5)


def reference_torso(length: np.ndarray, angle: np.ndarray) -> float:
    upright = np.isfinite(length) & np.isfinite(angle) & (angle < 40)
    pool = length[upright] if upright.any() else length[np.isfinite(length)]
    return float(np.median(pool)) if pool.size else float("nan")


def compose_alert(
    label: str,
    fall_active: bool,
    loiter_active: bool,
    intrusion_active: bool,
    forbidden_name: str,
    run_alert_in_forbidden: bool,
) -> Tuple[str, str]:
    if fall_active:
        return "ALERTE: CHUTE DETECTEE", "CRITIQUE"
    if loiter_active:
        return f"ALERTE: STATIONNEMENT EN ZONE INTERDITE - {forbidden_name}", "ALERTE"
    if intrusion_active and label == COURSE and run_alert_in_forbidden:
        return f"ALERTE: COURSE EN ZONE INTERDITE - {forbidden_name}", "ALERTE"
    if intrusion_active:
        return f"ALERTE: INTRUSION - {forbidden_name}", "ALERTE"
    if label == COURSE:
        return "AVERTISSEMENT: COURSE", "AVERTISSEMENT"
    return "", ""


def _zone_journal(events, frame_of, journal: List[JournalEntry]) -> None:
    levels = {"INTRUSION": "ALERTE", "STATIONNEMENT": "ALERTE"}
    for ev in events:
        journal.append(JournalEntry(
            ev.timestamp, frame_of(ev.timestamp), ev.kind,
            levels.get(ev.kind, "INFO"), ev.zone_id,
            (ev.zone_name + (" - " + ev.details if ev.details else "")),
        ))


def analyze_sequence(
    seq: LandmarkSequence,
    zone_set: ZoneSet,
    cfg: Optional[SurveillanceConfig] = None,
    classifier=None,
) -> AnalysisResult:
    cfg = cfg or SurveillanceConfig()
    n = seq.n_frames
    t0 = float(seq.timestamps[0])
    t_rel = seq.timestamps - t0
    hip, shoulder, ok = frame_midpoints(seq)
    length, angle = torso_length_and_angle(hip, shoulder)
    ref = reference_torso(length, angle)
    speed = frame_speed(hip, t_rel, ref)

    # ---- comportement ------------------------------------------------
    if cfg.engine == "mlp":
        if classifier is None:
            raise ValueError("engine='mlp' demande un classifieur chargé")
        segs = [(s.start - t0, s.end - t0, s.label, s.confidence)
                for s in classifier.predict_segments(seq)]
    else:
        # La « confiance » des règles est une couverture de pose, pas une
        # probabilité de classe : elle n'est pas affichée (NaN).
        segs = [(s.start_seconds, s.end_seconds, s.behavior, float("nan"))
                for s in replay_rules(seq)]
    labels: List[str] = []
    confidence = np.full(n, np.nan)
    for i, ti in enumerate(t_rel):
        label, conf = INCONNU, np.nan
        for s0, s1, name, c in segs:
            if s0 <= ti <= s1:
                label, conf = name, c
                break
        labels.append(label)
        confidence[i] = conf

    # ---- chute -----------------------------------------------------------
    falls = detect_falls(seq, cfg.fall)
    f_mask = fall_mask(falls, seq.timestamps)
    for i in np.where(f_mask)[0]:
        labels[i] = CHUTE
        confidence[i] = np.nan

    # ---- zones --------------------------------------------------------------
    monitor = ZoneMonitor(zone_set, seq.width, seq.height, cfg.enter_debounce_s,
                          cfg.loiter_seconds, cfg.gap_timeout_s)
    status: List[Optional[ZoneStatus]] = []
    journal: List[JournalEntry] = []

    def frame_of(ts: float) -> int:
        return int(np.clip(np.searchsorted(t_rel, ts), 0, n - 1))

    alert_text = [""] * n
    alert_level = [""] * n
    loiter_open: Dict[str, bool] = {}
    for i in range(n):
        point = (float(hip[i, 0]), float(hip[i, 1])) if ok[i] else None
        st, evs = monitor.update(float(t_rel[i]), point)
        status.append(st)
        _zone_journal(evs, frame_of, journal)
        for ev in evs:
            if ev.kind == "STATIONNEMENT":
                loiter_open[ev.zone_id] = True
            if ev.kind == "SORTIE_ZONE":
                loiter_open.pop(ev.zone_id, None)
        forb_active = ""
        if st is not None:
            for zid in st.forbidden_ids:
                if zid in st.dwell_s:
                    forb_active = next(z.name for z in zone_set.zones if z.zone_id == zid)
        alert_text[i], alert_level[i] = compose_alert(
            labels[i], bool(f_mask[i] and t_rel[i] >= _confirm_time(falls, t0, t_rel[i])),
            any(loiter_open.values()) and bool(forb_active),
            bool(forb_active), forb_active, cfg.run_is_alert_in_forbidden,
        )

    # ---- journal : chutes, comportements ----------------------------------------
    for ev in falls:
        rel = ev.t_confirmed - t0
        journal.append(JournalEntry(
            rel, frame_of(rel), "CHUTE", "CRITIQUE", "",
            f"bascule en {ev.t_lying - ev.t_start:.2f} s, descente des hanches "
            f"{ev.hip_drop_ratio:.1f} tronc, {'relevé' if ev.recovered else 'toujours au sol'}"
            + (", vers la caméra" if ev.foreshortened else ""),
        ))
    journal.sort(key=lambda e: (e.t, e.event))
    prev = None
    for i in range(n):
        if labels[i] != prev:
            run_in_forbidden = (
                labels[i] == COURSE and status[i] is not None
                and status[i].state == ETAT_INTERDIT
            )
            level = ("ALERTE" if run_in_forbidden else
                     "AVERTISSEMENT" if labels[i] == COURSE else "INFO")
            journal.append(JournalEntry(float(t_rel[i]), i, "COMPORTEMENT", level, "", labels[i]))
            prev = labels[i]
    journal.sort(key=lambda e: (e.t, e.event))

    return AnalysisResult(
        seq=seq, t_rel=t_rel, hip_px=hip, torso_angle=angle, speed_norm=speed,
        labels=labels, confidence=confidence, zone_status=status,
        alert_text=alert_text, alert_level=alert_level, journal=journal,
        falls=falls, monitor=monitor, segments=segs,
    )


def _confirm_time(falls: Sequence[FallEvent], t0: float, t_rel_i: float) -> float:
    """Instant (relatif) de confirmation de la chute active à t_rel_i."""

    for ev in falls:
        if ev.t_start - t0 <= t_rel_i <= ev.t_end - t0:
            return ev.t_confirmed - t0
    return float("inf")


def summarize(result: AnalysisResult) -> dict:
    n = result.seq.n_frames
    dt = 1.0 / result.seq.fps if result.seq.fps > 0 else 0.0
    durations: Dict[str, float] = {}
    for label in result.labels:
        durations[label] = durations.get(label, 0.0) + dt
    valid = np.isfinite(result.hip_px).all(axis=1)
    kinds: Dict[str, int] = {}
    for e in result.journal:
        kinds[e.event] = kinds.get(e.event, 0) + 1
    zone_names = {z.zone_id: z.name for z in result.monitor.zone_set.zones}
    return {
        "video": result.seq.source,
        "duree_s": round(n * dt, 2),
        "images": n,
        "fps": round(result.seq.fps, 2),
        "images_avec_hanches_valides_pct": round(100.0 * float(valid.mean()), 1) if n else 0.0,
        "duree_par_comportement_s": {k: round(v, 2) for k, v in sorted(durations.items())},
        "intrusions": result.monitor.intrusion_count,
        "chutes": len(result.falls),
        "evenements_par_type": kinds,
        "sejour_par_zone_s": {
            f"{zid} ({zone_names[zid]})": round(v, 2)
            for zid, v in result.monitor.total_dwell_s.items()
        },
        "comptage_lignes": result.monitor.line_counts,
        "vitesse_mediane_troncs_par_s": (
            None if not np.isfinite(result.speed_norm).any()
            else round(float(np.nanmedian(result.speed_norm)), 2)
        ),
    }


# ======================================================================
# Mode webcam : analyse image par image
# ======================================================================
@dataclass
class StreamState:
    label: str = INCONNU
    confidence: Optional[float] = None
    speed_norm: Optional[float] = None
    zone: Optional[ZoneStatus] = None
    alert_text: str = ""
    alert_level: str = ""
    new_events: List[JournalEntry] = field(default_factory=list)


class StreamAnalyzer:
    """Analyse causale pour la webcam.

    Garde ``buffer_s`` secondes de squelettes. Toutes les ``refresh_s``
    secondes, le comportement est recalculé sur la fin du tampon (règles :
    3 s ; MLP : dernière fenêtre de 1 s) et la chute est recherchée sur tout
    le tampon. Une chute confirmée reste active jusqu'à ce que le tronc soit
    à nouveau vertical pendant ``recover_s``.
    """

    def __init__(
        self, width: int, height: int, fps: float, zone_set: ZoneSet,
        cfg: Optional[SurveillanceConfig] = None, classifier=None,
        buffer_s: float = 4.0, refresh_s: float = 0.25,
    ) -> None:
        self.cfg = cfg or SurveillanceConfig()
        if self.cfg.engine == "mlp" and classifier is None:
            raise ValueError("engine='mlp' demande un classifieur chargé")
        self.width, self.height, self.fps = width, height, fps
        self.zone_set = zone_set
        self.classifier = classifier
        self.buffer_s, self.refresh_s = buffer_s, refresh_s
        self.monitor = ZoneMonitor(zone_set, width, height, self.cfg.enter_debounce_s,
                                   self.cfg.loiter_seconds, self.cfg.gap_timeout_s)
        self._buf: Deque[Tuple[float, np.ndarray]] = deque()
        self._last_refresh = -1e9
        self._label, self._conf = INCONNU, None
        self._fall_active = False
        self._fall_key: Optional[float] = None
        self._fall_ref = float("nan")   # longueur de tronc debout de la chute active
        self._loiter_open: Dict[str, bool] = {}
        self._prev_hip: Optional[Tuple[float, np.ndarray]] = None
        self._speed: Optional[float] = None
        self._ref_torso = float("nan")
        self._prev_label: Optional[str] = None

    def _sequence(self, last_s: Optional[float] = None) -> Optional[LandmarkSequence]:
        if len(self._buf) < 5:
            return None
        items = list(self._buf)
        if last_s is not None:
            t_end = items[-1][0]
            items = [it for it in items if it[0] >= t_end - last_s]
            if len(items) < 5:
                return None
        return LandmarkSequence(
            np.stack([r for _, r in items]), np.array([t for t, _ in items]),
            self.fps, self.width, self.height, "webcam",
        )

    def push(self, row: np.ndarray, t: float) -> StreamState:
        events: List[JournalEntry] = []
        self._buf.append((t, np.asarray(row, dtype=np.float64)))
        while self._buf and t - self._buf[0][0] > self.buffer_s:
            self._buf.popleft()

        one = LandmarkSequence(self._buf[-1][1][None], np.array([t]), self.fps,
                               self.width, self.height)
        hip1, sh1, ok1 = frame_midpoints(one)
        point = (float(hip1[0, 0]), float(hip1[0, 1])) if ok1[0] else None

        # vitesse instantanée lissée (moyenne exponentielle)
        if point is not None:
            cur = np.array(point)
            if self._prev_hip is not None and np.isfinite(self._ref_torso):
                dt = t - self._prev_hip[0]
                if 0 < dt <= self.cfg.gap_timeout_s:
                    inst = float(np.hypot(*(cur - self._prev_hip[1])) / dt / self._ref_torso)
                    self._speed = inst if self._speed is None else 0.7 * self._speed + 0.3 * inst
            self._prev_hip = (t, cur)
        else:
            self._prev_hip = None
            self._speed = None

        if t - self._last_refresh >= self.refresh_s:
            self._last_refresh = t
            self._refresh(t, events)

        status, zev = self.monitor.update(t, point)
        for ev in zev:
            events.append(JournalEntry(
                t, 0, ev.kind, {"INTRUSION": "ALERTE", "STATIONNEMENT": "ALERTE"}.get(ev.kind, "INFO"),
                ev.zone_id, ev.zone_name + (" - " + ev.details if ev.details else ""),
            ))
            if ev.kind == "STATIONNEMENT":
                self._loiter_open[ev.zone_id] = True
            if ev.kind == "SORTIE_ZONE":
                self._loiter_open.pop(ev.zone_id, None)

        forb_name = ""
        if status is not None:
            for zid in status.forbidden_ids:
                if zid in status.dwell_s:
                    forb_name = next(z.name for z in self.zone_set.zones if z.zone_id == zid)
        label = CHUTE if self._fall_active else self._label
        if label != self._prev_label:
            lvl = ("ALERTE" if label == COURSE and forb_name else
                   "AVERTISSEMENT" if label == COURSE else "INFO")
            events.append(JournalEntry(t, 0, "COMPORTEMENT", lvl, "", label))
            self._prev_label = label
        text, level = compose_alert(
            label, self._fall_active, any(self._loiter_open.values()) and bool(forb_name),
            bool(forb_name), forb_name, self.cfg.run_is_alert_in_forbidden,
        )
        return StreamState(label, self._conf, self._speed, status, text, level, events)

    def _refresh(self, t: float, events: List[JournalEntry]) -> None:
        seq = self._sequence()
        if seq is None:
            return
        hip, sh, _ = frame_midpoints(seq)
        length, angle = torso_length_and_angle(hip, sh)
        ref = reference_torso(length, angle)
        if np.isfinite(ref):
            self._ref_torso = ref

        # comportement
        recent = self._sequence(last_s=3.0 if self.cfg.engine == "rules" else 1.0)
        if recent is not None and recent.duration >= 0.9:
            if self.cfg.engine == "rules":
                segs = replay_rules(recent)
                self._label = label_at(segs, float(recent.timestamps[-1] - recent.timestamps[0]))
                self._conf = None
            else:
                _, probs = self.classifier.predict_windows(recent, hop_s=0.25)
                if len(probs):
                    k = int(probs[-1].argmax())
                    self._label = self.classifier.classes[k]
                    self._conf = float(probs[-1][k])

        # chute
        if not self._fall_active:
            for ev in detect_falls(seq, self.cfg.fall):
                if ev.t_confirmed <= t and (self._fall_key is None or ev.t_start > self._fall_key):
                    self._fall_active = True
                    self._fall_key = ev.t_start
                    self._fall_ref = ev.ref_torso_px
                    events.append(JournalEntry(
                        t, 0, "CHUTE", "CRITIQUE", "",
                        f"hanches descendues de {ev.hip_drop_ratio:.1f} tronc"
                        + (" (chute vers la caméra)" if ev.foreshortened else ""),
                    ))
        else:
            # Relevé = tronc redressé (angle faible) ET retrouvant sa hauteur
            # debout : l'angle 2D seul resterait faible après une chute vers
            # la caméra et éteindrait l'alerte aussitôt.
            fcfg = self.cfg.fall
            in_tail = seq.timestamps >= t - fcfg.recover_s
            tail = angle[in_tail]
            valid = np.isfinite(tail)
            standing = tail < fcfg.recover_angle_deg
            if fcfg.use_collapse_cue and np.isfinite(self._fall_ref) and self._fall_ref > 0:
                height = (hip[:, 1] - sh[:, 1])[in_tail] / self._fall_ref
                valid &= np.isfinite(height)
                standing &= height >= fcfg.recover_ratio_min
            if int(valid.sum()) >= 3 and bool(standing[valid].all()):
                self._fall_active = False
