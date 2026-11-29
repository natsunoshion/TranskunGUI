"""DuET integration and unified Transkun v2 media-to-score backend for TranskunGUI.

Supports:
- Arbitrary audio/video media files (via FFmpeg) with NO 4-minute duration cap.
- Direct Performance MIDI (.mid/.midi) input into DuET score transcription.
- Beat-Mapped Expressive Sheet MIDI export:
  * Track 0: Per-beat `set_tempo` map from DuET's built-in beat grid (`build_grid` + `frames.csv`),
    plus `time_signature` & `key_signature` so DAW barlines match the real musical bars/beats.
  * Note onsets: Mapped via the exact inverse of Track 0's tempo map so playback timing is
    bit-accurate (<0.5 ms) and arpeggios / rubato are NEVER collapsed.
  * Velocities: 100% preserved from the original performance.
  * Pedal (CC64): supports 'original' (原演奏踏板) or 'score' (DuET 乐谱规整踏板).
  * Tracks & Durations: Split into `staff_0` (RH) and `staff_1` (LH) by DuET, regularizing ONLY
    note durations (`note_off`) with same-pitch overlap truncation.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import wave
from fractions import Fraction as F
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

DEFAULT_UNIFIED_ENV_ROOT = Path("/Users/luciendu/Documents/Codex/2026-11-29/new-chat-6")
DEFAULT_DUET_MODEL_ID = "Wayne42/DuET"


def configure_runtime_environment(base_dir: Optional[Path] = None) -> None:
    """Ensure Homebrew/local FFmpeg and shared HF cache are discoverable."""
    extra_bins = ["/opt/homebrew/bin", "/usr/local/bin"]
    if base_dir is not None:
        ffmpeg_local = str(Path(base_dir) / "ffmpeg_bin")
        extra_bins.insert(0, ffmpeg_local)

    current_path = os.environ.get("PATH", "").split(os.pathsep)
    for bin_dir in reversed(extra_bins):
        if os.path.isdir(bin_dir) and bin_dir not in current_path:
            current_path.insert(0, bin_dir)
    os.environ["PATH"] = os.pathsep.join(p for p in current_path if p)

    if not os.environ.get("HF_HOME"):
        shared_hf_cache = DEFAULT_UNIFIED_ENV_ROOT / ".hf-cache"
        if shared_hf_cache.is_dir():
            os.environ["HF_HOME"] = str(shared_hf_cache)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


_MODEL_LOCK = threading.Lock()
_TRANSKUN_CACHE: dict[tuple[str, str], object] = {}
_DUET_CACHE: dict[tuple[str, str], object] = {}


def resolve_device(use_cuda: bool = True) -> str:
    if use_cuda and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def is_midi_file(file_path: str | Path) -> bool:
    path = Path(file_path)
    if path.suffix.lower() in {".mid", ".midi"}:
        return True
    try:
        with path.open("rb") as f:
            return f.read(4) == b"MThd"
    except OSError:
        return False


def probe_media_duration(file_path: str | Path) -> Optional[float]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        res = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode == 0 and res.stdout.strip():
            return float(res.stdout.strip())
    except Exception:
        return None
    return None


def get_transkun_model(device: str = "cpu", model_dir: Optional[str | Path] = None):
    """Load and cache Transkun v2 model (compatible with PyTorch 2.6+ weights_only)."""
    key_dir = str(Path(model_dir).resolve()) if model_dir else "package"
    cache_key = (device, key_dir)
    with _MODEL_LOCK:
        if cache_key in _TRANSKUN_CACHE:
            return _TRANSKUN_CACHE[cache_key]

        if model_dir is not None:
            weight_path = Path(model_dir) / "2.0.pt"
            conf_path = Path(model_dir) / "2.0.conf"
            if weight_path.is_file() and conf_path.is_file():
                import moduleconf

                conf_manager = moduleconf.parseFromFile(str(conf_path))
                TransKun = conf_manager["Model"].module.TransKun
                conf = conf_manager["Model"].config
                checkpoint = torch.load(
                    str(weight_path), map_location="cpu", weights_only=False
                )
                model = TransKun(conf=conf)
                state = checkpoint.get("best_state_dict", checkpoint.get("state_dict"))
                if state is None:
                    raise ValueError(f"Transkun checkpoint missing model state: {weight_path}")
                model.load_state_dict(state, strict=False)
                model.to(device).eval()
                _TRANSKUN_CACHE[cache_key] = model
                return model

        from duet.audio import load_audio_model

        model = load_audio_model(device)
        _TRANSKUN_CACHE[cache_key] = model
        return model


def _find_cached_duet_snapshot(model_id: str) -> Optional[Path]:
    """Locate a cached Hugging Face snapshot directory for model_id regardless of import order."""
    if "/" not in model_id:
        return None
    repo_folder = "models--" + model_id.replace("/", "--")
    candidate_hf_homes = []
    if os.environ.get("HF_HOME"):
        candidate_hf_homes.append(Path(os.environ["HF_HOME"]))
    candidate_hf_homes.append(DEFAULT_UNIFIED_ENV_ROOT / ".hf-cache")
    candidate_hf_homes.append(Path.home() / ".cache" / "huggingface")

    for hf_home in candidate_hf_homes:
        snapshots_dir = hf_home / "hub" / repo_folder / "snapshots"
        if snapshots_dir.is_dir():
            for snap in sorted(snapshots_dir.iterdir(), reverse=True):
                if (snap / "config.json").is_file() and (snap / "model.safetensors").is_file():
                    return snap
    return None


def get_duet_model(device: str = "cpu", model_id: str = DEFAULT_DUET_MODEL_ID):
    """Load and cache DuET model, preferring local HF cache first."""
    cache_key = (device, model_id)
    with _MODEL_LOCK:
        if cache_key in _DUET_CACHE:
            return _DUET_CACHE[cache_key]

        from duet import DuET

        cached_snapshot = _find_cached_duet_snapshot(model_id)
        if cached_snapshot is not None:
            model = DuET.from_pretrained(str(cached_snapshot), device=device, local_files_only=True)
        else:
            try:
                model = DuET.from_pretrained(model_id, device=device, local_files_only=True)
            except Exception:
                model = DuET.from_pretrained(model_id, device=device, local_files_only=False)

        _DUET_CACHE[cache_key] = model
        return model


def decode_media_to_wav(media_path: str | Path, output_wav: str | Path, sample_rate: int = 44100) -> float:
    """Decode any audio or video media file to 16-bit PCM WAV without any duration truncation."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "找不到 FFmpeg，无法解码音视频文件。请安装 FFmpeg 并确保其在 PATH 中。"
        )
    media_path = Path(media_path)
    output_wav = Path(output_wav)
    result = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(media_path.resolve()),
            "-map",
            "0:a:0",
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            str(output_wav),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg 解码失败: {result.stderr.strip()}")

    with wave.open(str(output_wav), "rb") as stream:
        frames = stream.getnframes()
        rate = stream.getframerate()
        if frames <= 0 or rate <= 0:
            raise ValueError("音频文件不包含有效采样数据。")
        return frames / float(rate)


def transcribe_media_to_performance_midi(
    media_path: str | Path,
    output_midi_path: str | Path,
    *,
    device: str = "cpu",
    model_dir: Optional[str | Path] = None,
) -> dict:
    """Transcribe full-length audio/media to Performance MIDI using Transkun v2."""
    from transkun.Data import writeMidi

    model = get_transkun_model(device=device, model_dir=model_dir)
    output_midi_path = Path(output_midi_path)
    output_midi_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="transkun-decode-") as tmp_dir:
        decoded_wav = Path(tmp_dir) / "decoded.wav"
        duration_sec = decode_media_to_wav(media_path, decoded_wav, sample_rate=int(model.fs))
        with wave.open(str(decoded_wav), "rb") as stream:
            channels = stream.getnchannels()
            raw_samples = np.frombuffer(
                stream.readframes(stream.getnframes()), dtype="<i2"
            )
        if not raw_samples.size:
            raise ValueError("音频文件不包含有效采样数据。")
        audio_tensor = torch.from_numpy(
            raw_samples.reshape(-1, channels).astype(np.float32) / 32768.0
        ).to(device)

    with torch.inference_mode():
        notes_est = model.transcribe(
            audio_tensor,
            stepInSecond=None,
            segmentSizeInSecond=None,
            discardSecondHalf=False,
        )

    midi_obj = writeMidi(notes_est)
    midi_obj.write(str(output_midi_path))
    return {
        "midi_path": str(output_midi_path),
        "duration_sec": duration_sec,
        "note_count": len(notes_est),
    }


def _build_duet_beat_grid(
    npz: dict,
    ref_onset: np.ndarray,
    frames_csv_path: Optional[Path] = None,
) -> tuple[np.ndarray, int, int, int]:
    """Use DuET's built-in meter + frame-fused beat grid (`build_grid`) to obtain
    exact performance seconds `G[b]` for every musical beat `b`.
    """
    bar_starts = np.asarray(npz["bar_starts"], dtype=np.float64)
    bar_lengths = np.asarray(npz["bar_lengths"], dtype=np.float64)
    meters = [str(m) for m in npz["meters"]]
    num, den = 4, 4
    if meters and "/" in meters[0]:
        parts = meters[0].split("/", 1)
        num, den = int(parts[0]), int(parts[1])
    bar_q = max(1, int(round(num * 4 / den)))

    if frames_csv_path is not None and frames_csv_path.is_file():
        try:
            import pandas as pd
            from duet.readable.config import Config
            from duet.readable.meter import analyse as analyse_meter
            from duet.readable.grid import build_grid, fix_rewinds

            frames = pd.read_csv(frames_csv_path)
            cfg = Config()
            noop = lambda _msg: None
            M, q_model, _qd_model, _to_old, model_bars = analyse_meter(npz, ref_onset, noop)
            num, den = int(M.num), int(M.den)
            bar_q = max(1, int(round(float(M.bar_q))))
            q = q_model.copy()
            if model_bars is None:
                q = fix_rewinds(ref_onset, q, float(M.bar_q), cfg, noop, None)
            grid_bars = None if model_bars is None else (
                np.array([b[0] for b in model_bars]),
                np.array([b[3] for b in model_bars]),
            )
            G, shift_at = build_grid(
                frames, ref_onset, q, M.bar_q, cfg, noop, pulse=M.pulse_q, bars=grid_bars
            )
            vote = getattr(shift_at, "half_vote", None)
            if (
                cfg.half_bar_shift
                and model_bars is None
                and vote
                and vote[0] >= cfg.half_bar_min_downbeats
                and vote[2] >= cfg.half_bar_share
                and vote[1] <= cfg.half_bar_max_on_bar
            ):
                q = q + float(M.bar_q) / 2.0
                G, _ = build_grid(
                    frames, ref_onset, q, M.bar_q, cfg, noop, pulse=M.pulse_q, bars=None
                )
            G = np.asarray(G, dtype=np.float64)
            if len(G) >= 2 and np.all(np.isfinite(G)):
                return G, num, den, bar_q
        except Exception:
            pass

    score_notes = np.asarray(npz["notes"], dtype=np.float64)
    sq = score_notes[:, 1]
    ps = ref_onset
    total_beats = max(bar_q, int(np.ceil(float(bar_starts[-1] + bar_lengths[-1]))) if len(bar_starts) else 4)
    anchor_q, anchor_t = [], []
    for b in range(len(bar_starts)):
        mask = (sq >= bar_starts[b]) & (sq < bar_starts[b] + bar_lengths[b])
        if np.any(mask):
            anchor_q.append(float(np.median(sq[mask])))
            anchor_t.append(float(np.median(ps[mask])))
    if len(anchor_q) >= 2:
        aq = np.asarray(anchor_q, dtype=np.float64)
        at = np.asarray(anchor_t, dtype=np.float64)
        for i in range(1, len(at)):
            dq = max(1e-3, aq[i] - aq[i - 1])
            at[i] = float(np.clip(at[i], at[i - 1] + dq * 0.2, at[i - 1] + dq * 2.0))
        beats = np.arange(total_beats + 1, dtype=np.float64)
        G = np.interp(beats, aq, at)
        left_slope = float(np.clip((at[1] - at[0]) / max(1e-3, aq[1] - aq[0]), 0.2, 2.0))
        right_slope = float(np.clip((at[-1] - at[-2]) / max(1e-3, aq[-1] - aq[-2]), 0.2, 2.0))
        G[beats < aq[0]] = at[0] + (beats[beats < aq[0]] - aq[0]) * left_slope
        G[beats > aq[-1]] = at[-1] + (beats[beats > aq[-1]] - aq[-1]) * right_slope
        return G, num, den, bar_q

    spq = 0.5
    t0 = float(ps.min()) if len(ps) else 0.0
    return t0 + np.arange(total_beats + 1, dtype=np.float64) * spq, num, den, bar_q


def _compute_score_pedal_events(
    perf_pedal_time: np.ndarray,
    perf_pedal_value: np.ndarray,
    t_origin: float,
    T_midi: np.ndarray,
    beat_indices: np.ndarray,
    note_onset_beats: list[float],
    ticks_per_beat: int,
    max_note_tick: int,
) -> list[tuple[int, int]]:
    """Compute DuET score-quantized pedal CC64 events (matching duet/readable/layout.py):
    - Press snapped to the note attack it follows (within 1 beat, else nearest 8th note).
    - Short release+press gaps (<= 0.5 beat) merged into a crisp pedal change at the press beat.
    - Release snapped to the nearest 8th note.
    """
    all_on = sorted(set(note_onset_beats))
    marks: list[tuple[F, str]] = []
    for pt, pv in zip(perf_pedal_time, perf_pedal_value):
        t_rel = max(0.0, float(pt) - t_origin)
        xb = float(np.interp(t_rel, T_midi, beat_indices))
        if int(pv) > 0:
            prevs = [o for o in all_on if o <= xb + 0.05 and (xb - o) < 1.0]
            pos = F(prevs[-1]).limit_denominator(48) if prevs else F(round(xb * 2), 2)
            if marks and marks[-1][1] == "stop" and (pos - marks[-1][0]) <= F(1, 2):
                marks[-1] = (pos, "change")
            elif not marks or marks[-1][1] == "stop":
                marks.append((pos, "start"))
        elif marks and marks[-1][1] != "stop":
            stop_pos = F(round(xb * 2), 2)
            if stop_pos > marks[-1][0]:
                marks.append((stop_pos, "stop"))

    pedal_events: list[tuple[int, int]] = []
    for pos, kind in marks:
        tick = max(0, int(round(float(pos) * ticks_per_beat)))
        if kind == "start":
            pedal_events.append((tick, 127))
        elif kind == "change":
            # Crisp MIDI pedal change: release briefly right before the beat, re-press on the beat.
            pedal_events.append((max(0, tick - 20), 0))
            pedal_events.append((tick, 127))
        elif kind == "stop":
            pedal_events.append((tick, 0))

    if pedal_events and pedal_events[-1][1] == 127:
        pedal_events.append((max(max_note_tick, pedal_events[-1][0] + 1), 0))
    return pedal_events


def build_expressive_sheet_midi(
    performance_midi_path: str | Path,
    score_npz_path: str | Path,
    notes_json_path: str | Path,
    output_midi_path: str | Path,
    *,
    frames_csv_path: Optional[str | Path] = None,
    pedal_mode: str = "original",
    apply_beat_mapping: bool = True,
) -> dict:
    """Build a two-staff Sheet MIDI using DuET's hand separation and musical durations,
    keeping EVERY note's original onset time and velocity intact.

    - apply_beat_mapping=True  -> Writes DuET's per-beat Tempo Track (Beats Mapping) + time/key signatures.
    - apply_beat_mapping=False -> Keeps fixed 120 BPM linear timeline (no beat mapping), regularizing
      only note lengths & left/right hand tracks while preserving exact original onsets, velocities, and pedal.
    - pedal_mode: 'original' (原演奏踏板) or 'score' (DuET 乐谱规整踏板).
    """
    import mido
    from duet.midi import read_performance_midi

    pedal_mode = (pedal_mode or "original").lower()
    if pedal_mode not in {"original", "score"}:
        pedal_mode = "original"

    perf = read_performance_midi(Path(performance_midi_path))
    npz = dict(np.load(str(score_npz_path), allow_pickle=False))
    records = json.loads(Path(notes_json_path).read_text(encoding="utf-8"))

    score_notes = np.asarray(npz["notes"], dtype=np.float64)
    bar_starts = np.asarray(npz["bar_starts"], dtype=np.float64)
    keys = np.asarray(npz["keys"], dtype=np.int64)

    input_ids = np.asarray([int(r["input_id"]) for r in records], dtype=np.int64)
    ref_onset = perf["ref_onset"][input_ids]
    ref_offset = perf["ref_offset"][input_ids]
    ref_vel = np.clip(perf["ref_vel"][input_ids], 1, 127).astype(np.int64)

    frames_path = Path(frames_csv_path) if frames_csv_path is not None else None
    G, num, den, bar_q = _build_duet_beat_grid(npz, ref_onset, frames_path)

    min_event_t = float(ref_onset.min())
    max_event_t = float(ref_offset.max())
    if len(perf.get("pedal_time", [])) > 0:
        min_event_t = min(min_event_t, float(perf["pedal_time"].min()))
        max_event_t = max(max_event_t, float(perf["pedal_time"].max()))

    head_spq = float(np.clip(np.median(np.diff(G[: min(len(G), 9)])), 0.2, 2.0))
    tail_spq = float(np.clip(np.median(np.diff(G[max(0, len(G) - 9) :])), 0.2, 2.0))

    prepended_bars = 0
    while G[0] > min_event_t + 1e-4:
        prefix = G[0] - np.arange(bar_q, 0, -1, dtype=np.float64) * head_spq
        G = np.concatenate([prefix, G])
        prepended_bars += 1

    while G[-1] < max_event_t + tail_spq * 4:
        suffix = G[-1] + np.arange(1, bar_q + 1, dtype=np.float64) * tail_spq
        G = np.concatenate([G, suffix])

    beat_tempos_us: list[int] = []
    for b in range(len(G) - 1):
        dt = float(np.clip(G[b + 1] - G[b], 0.15, 2.5))
        beat_tempos_us.append(int(round(dt * 1_000_000)))

    T_grid = np.zeros(len(beat_tempos_us) + 1, dtype=np.float64)
    for b, t_us in enumerate(beat_tempos_us):
        T_grid[b + 1] = T_grid[b] + t_us / 1_000_000.0
    beat_indices = np.arange(len(T_grid), dtype=np.float64)

    ticks_per_beat = 960
    midi = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)
    meta = mido.MidiTrack()
    midi.tracks.append(meta)

    if apply_beat_mapping:
        t_origin = float(G[0])

        def perf_sec_to_tick(t_perf: float) -> int:
            t_rel = max(0.0, float(t_perf) - t_origin)
            beat_pos = float(np.interp(t_rel, T_grid, beat_indices))
            return max(0, int(round(beat_pos * ticks_per_beat)))

        meta_events: list[tuple[int, int, mido.MetaMessage]] = []
        meta_events.append((0, 0, mido.MetaMessage("time_signature", numerator=num, denominator=den)))

        key_names = (
            "Cb", "Gb", "Db", "Ab", "Eb", "Bb", "F", "C",
            "G", "D", "A", "E", "B", "F#", "C#",
        )
        last_key = None
        bar_shift_beats = prepended_bars * bar_q
        for start, fifths in zip(bar_starts, keys):
            f_int = int(fifths)
            if -7 <= f_int <= 7 and f_int != last_key:
                tick = max(0, int(round((float(start) + bar_shift_beats) * ticks_per_beat)))
                meta_events.append((tick, 1, mido.MetaMessage("key_signature", key=key_names[f_int + 7])))
                last_key = f_int

        last_tempo_us = None
        for b, t_us in enumerate(beat_tempos_us):
            if last_tempo_us is None or t_us != last_tempo_us:
                meta_events.append((b * ticks_per_beat, 2, mido.MetaMessage("set_tempo", tempo=t_us)))
                last_tempo_us = t_us

        meta_events.sort(key=lambda item: (item[0], item[1]))
        prev_tick = 0
        for tick, _, msg in meta_events:
            meta.append(msg.copy(time=max(0, tick - prev_tick)))
            prev_tick = tick
        meta.append(mido.MetaMessage("end_of_track", time=0))
    else:
        # Fixed 120 BPM linear timeline (1920 ticks/sec, identical to Transkun's performance.mid)
        t_origin = 0.0
        ticks_per_sec = ticks_per_beat * 2.0  # 960 PPQ @ 120 BPM = 1920 ticks/s

        def perf_sec_to_tick(t_perf: float) -> int:
            return max(0, int(round(max(0.0, float(t_perf)) * ticks_per_sec)))

        meta.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
        meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        meta.append(mido.MetaMessage("end_of_track", time=0))

    grouped: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    note_onset_beats_for_pedal: list[float] = []
    grid_origin = float(G[0])

    for k in range(len(score_notes)):
        pitch = int(score_notes[k, 0])
        dur_q = float(score_notes[k, 2])
        staff = int(score_notes[k, 3])
        if staff not in (0, 1):
            staff = 0 if pitch >= 60 else 1

        t_on = float(ref_onset[k])
        t_off_orig = float(ref_offset[k])
        vel = int(ref_vel[k])
        on_tick = perf_sec_to_tick(t_on)

        # Beat position on DuET's grid for computing score-aligned pedal & local tempo
        beat_pos_grid = float(np.interp(max(0.0, t_on - grid_origin), T_grid, beat_indices))
        note_onset_beats_for_pedal.append(beat_pos_grid)

        if dur_q > 0:
            if apply_beat_mapping:
                dur_ticks = max(int(round(0.0625 * ticks_per_beat)), int(round(dur_q * ticks_per_beat)))
                off_tick = on_tick + dur_ticks
            else:
                b_idx = int(np.clip(int(beat_pos_grid), 0, len(beat_tempos_us) - 1))
                local_spq = beat_tempos_us[b_idx] / 1_000_000.0
                dur_sec = max(0.03, dur_q * local_spq)
                off_tick = max(on_tick + 1, perf_sec_to_tick(t_on + dur_sec))
        else:
            off_tick = max(on_tick + 1, perf_sec_to_tick(t_off_orig))

        grouped.setdefault((staff, pitch), []).append((on_tick, off_tick, vel))

    staff_notes: dict[int, list[tuple[int, int, int, int]]] = {0: [], 1: []}
    for (staff, pitch), items in sorted(grouped.items()):
        by_onset: dict[int, tuple[int, int]] = {}
        for on_tick, off_tick, vel in items:
            if on_tick in by_onset:
                old_off, old_vel = by_onset[on_tick]
                by_onset[on_tick] = (max(old_off, off_tick), max(old_vel, vel))
            else:
                by_onset[on_tick] = (off_tick, vel)
        ordered = sorted(by_onset.items())
        for idx, (on_tick, (off_tick, vel)) in enumerate(ordered):
            if idx + 1 < len(ordered) and off_tick > ordered[idx + 1][0]:
                off_tick = max(on_tick + 1, ordered[idx + 1][0] - 1)
            staff_notes[staff].append((pitch, on_tick, off_tick, vel))

    max_note_tick = max(
        (off for s_list in staff_notes.values() for _, _, off, _ in s_list),
        default=0,
    )

    pedal_events: list[tuple[int, int]] = []
    has_perf_pedal = len(perf.get("pedal_time", [])) > 0
    if pedal_mode == "original" and has_perf_pedal:
        last_val = None
        for pt, pv in zip(perf["pedal_time"], perf["pedal_value"]):
            cc_val = 127 if int(pv) > 0 else 0
            if cc_val != last_val:
                pedal_events.append((perf_sec_to_tick(float(pt)), cc_val))
                last_val = cc_val
        if last_val == 127:
            pedal_events.append((max(max_note_tick, pedal_events[-1][0] + 1), 0))
    elif pedal_mode == "score" and has_perf_pedal:
        grid_pedal_ticks = _compute_score_pedal_events(
            perf["pedal_time"],
            perf["pedal_value"],
            grid_origin,
            T_grid,
            beat_indices,
            note_onset_beats_for_pedal,
            ticks_per_beat,
            max_note_tick,
        )
        if apply_beat_mapping:
            pedal_events = grid_pedal_ticks
        else:
            # Convert score-grid beat positions back to absolute performance seconds on the 120 BPM timeline.
            for g_tick, cc_val in grid_pedal_ticks:
                g_beat = g_tick / float(ticks_per_beat)
                t_sec = grid_origin + float(np.interp(g_beat, beat_indices, T_grid))
                pedal_events.append((perf_sec_to_tick(t_sec), cc_val))

    total_written_notes = 0
    for staff in (0, 1):
        track = mido.MidiTrack()
        midi.tracks.append(track)
        track.append(mido.MetaMessage("track_name", name=f"staff_{staff}", time=0))
        track.append(mido.Message("program_change", channel=0, program=0, time=0))

        events: list[tuple[int, int, mido.Message]] = []
        for pitch, on_tick, off_tick, vel in staff_notes[staff]:
            events.append((on_tick, 2, mido.Message("note_on", channel=0, note=pitch, velocity=vel)))
            events.append((off_tick, 0, mido.Message("note_off", channel=0, note=pitch, velocity=0)))
            total_written_notes += 1

        if staff == 0 and pedal_events:
            for tick, cc_val in pedal_events:
                events.append((tick, 1, mido.Message("control_change", channel=0, control=64, value=cc_val)))

        events.sort(key=lambda item: (item[0], item[1]))
        prev_tick = 0
        for tick, _, msg in events:
            track.append(msg.copy(time=max(0, tick - prev_tick)))
            prev_tick = tick
        track.append(mido.MetaMessage("end_of_track", time=0))

    output_midi_path = Path(output_midi_path)
    output_midi_path.parent.mkdir(parents=True, exist_ok=True)
    midi.save(str(output_midi_path))

    bpms = [60_000_000.0 / t_us for t_us in beat_tempos_us]
    return {
        "path": str(output_midi_path),
        "notes": total_written_notes,
        "median_bpm": float(np.median(bpms)) if (apply_beat_mapping and bpms) else 120.0,
        "tempo_events": len(beat_tempos_us) if apply_beat_mapping else 1,
        "time_signature": f"{num}/{den}" if apply_beat_mapping else "4/4",
        "time_origin_sec": t_origin,
        "length_sec": float(midi.length),
        "pedal_mode": pedal_mode,
        "pedal_events": len(pedal_events),
        "beat_mapped": apply_beat_mapping,
    }


def run_duet_score_transcription(
    performance_midi_path: str | Path,
    output_dir: str | Path,
    *,
    title: str,
    file_stem: Optional[str] = None,
    device: str = "cpu",
    model_id: str = DEFAULT_DUET_MODEL_ID,
    auto_keys: bool = True,
    auto_spelling: bool = True,
    auto_runs: bool = True,
    auto_gliss: bool = True,
    pedal_mode: str = "original",
    include_quantized_midi: bool = False,
    include_extra_outputs: bool = False,
    progress_callback: Optional[Callable[[dict], None]] = None,
) -> dict:
    """Run DuET on a full-length Performance MIDI to generate:
    - <stem>_score.midi (duration-regularized & two-hand split + DuET per-beat Beats Mapping)
    - <stem>_score.musicxml (readable piano sheet music)
    - Optional <stem>_quantized.mid (if include_quantized_midi=True: duration-regularized, no beat mapping)
    """
    from duet.readable.config import Config

    stem = file_stem or title
    model = get_duet_model(device=device, model_id=model_id)
    engraving_cfg = Config(
        auto_keys=bool(auto_keys),
        auto_spelling=bool(auto_spelling),
        auto_runs=bool(auto_runs),
        auto_gliss=bool(auto_gliss),
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    work_dir = output_dir / "_duet_stage"
    if work_dir.exists():
        shutil.rmtree(work_dir)

    report = model.transcribe(
        Path(performance_midi_path),
        work_dir,
        progress=progress_callback,
        title=title,
        engraving_config=engraving_cfg,
    )

    published_files: list[str] = []

    quantized_midi_path = output_dir / f"{stem}_quantized.mid"
    expressive_midi_path = output_dir / f"{stem}_score.midi"
    expressive_info = None
    quantized_info = None
    if (work_dir / "score.npz").is_file() and (work_dir / "notes.json").is_file():
        expressive_info = build_expressive_sheet_midi(
            performance_midi_path,
            work_dir / "score.npz",
            work_dir / "notes.json",
            expressive_midi_path,
            frames_csv_path=work_dir / "frames.csv",
            pedal_mode=pedal_mode,
            apply_beat_mapping=True,
        )
        published_files.append(str(expressive_midi_path))

        if include_quantized_midi:
            quantized_info = build_expressive_sheet_midi(
                performance_midi_path,
                work_dir / "score.npz",
                work_dir / "notes.json",
                quantized_midi_path,
                frames_csv_path=work_dir / "frames.csv",
                pedal_mode=pedal_mode,
                apply_beat_mapping=False,
            )
            published_files.append(str(quantized_midi_path))
    elif (work_dir / "score.mid").is_file():
        shutil.copy2(work_dir / "score.mid", expressive_midi_path)
        published_files.append(str(expressive_midi_path))

    musicxml_path = output_dir / f"{stem}_score.musicxml"
    if (work_dir / "score.musicxml").is_file():
        shutil.copy2(work_dir / "score.musicxml", musicxml_path)
        published_files.append(str(musicxml_path))

    extra_mapping = [
        ("score.mid", f"{stem}_raw_120bpm.mid"),
        ("review.json", f"{stem}_review.json"),
        ("report.json", f"{stem}_report.json"),
        ("notes.json", f"{stem}_notes.json"),
        ("score.npz", f"{stem}_score.npz"),
        ("frames.csv", f"{stem}_frames.csv"),
    ]
    if include_extra_outputs:
        for src_name, dst_name in extra_mapping:
            src_path = work_dir / src_name
            if src_path.is_file():
                dst_path = output_dir / dst_name
                shutil.copy2(src_path, dst_path)
                published_files.append(str(dst_path))

    shutil.rmtree(work_dir, ignore_errors=True)

    return {
        "files": published_files,
        "report": report,
        "quantized_midi": quantized_info,
        "expressive_midi": expressive_info,
        "score_midi": str(expressive_midi_path) if expressive_midi_path.is_file() else None,
        "musicxml": str(musicxml_path) if musicxml_path.is_file() else None,
    }
