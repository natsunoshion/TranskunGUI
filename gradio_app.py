import html
import math
import os
import queue
import re
import shutil
import tempfile
import threading
import time
import traceback
import unicodedata
import urllib.parse
import uuid
import zipfile
from pathlib import Path

from duet_integration import (
    DEFAULT_DUET_MODEL_ID,
    configure_runtime_environment,
    is_midi_file,
    probe_media_duration,
    resolve_device,
    run_duet_score_transcription,
    transcribe_media_to_performance_midi,
)

os.environ["NO_PROXY"] = "localhost, 127.0.0.1, ::1"

current_dir = Path(__file__).resolve().parent
configure_runtime_environment(current_dir)

import gradio as gr
import gradio_client.utils as _gc_utils
import torch

cuda_available = torch.cuda.is_available()

JOBS_ROOT = Path(tempfile.gettempdir()) / "transkun_duet_jobs"
JOBS_ROOT.mkdir(parents=True, exist_ok=True)
JOB_TTL_SECONDS = 6 * 3600


def _safe_preserve_unicode_filename(filename: str, max_bytes: int = 200) -> str:
    """Keep CJK brackets like 【】「」 on Gradio upload; strip only OS-unsafe/control chars."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "", str(filename))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return "uploaded_file"
    encoded = cleaned.encode("utf-8")
    if len(encoded) > max_bytes:
        p = Path(cleaned)
        ext = p.suffix
        stem = p.stem
        budget = max(12, max_bytes - len(ext.encode("utf-8")) - 3)
        while len(stem.encode("utf-8")) > budget and len(stem) > 4:
            stem = stem[:-1]
        cleaned = f"{stem}{ext}"
    return cleaned


_gc_utils.strip_invalid_filename_characters = _safe_preserve_unicode_filename


def _char_display_width(ch: str) -> int:
    return 2 if unicodedata.east_asian_width(ch) in {"W", "F"} else 1


def _display_width(text: str) -> int:
    return sum(_char_display_width(ch) for ch in text)


def _middle_truncate_stem(stem: str, max_cols: int = 28) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "", str(stem))
    cleaned = re.sub(r"\s+", " ", cleaned).strip() or "output"
    if _display_width(cleaned) <= max_cols:
        return cleaned
    head_budget = max(4, (max_cols - 1) // 2)
    tail_budget = max(4, max_cols - 1 - head_budget)
    head, w = [], 0
    for ch in cleaned:
        cw = _char_display_width(ch)
        if w + cw > head_budget:
            break
        head.append(ch)
        w += cw
    tail, w = [], 0
    for ch in reversed(cleaned):
        cw = _char_display_width(ch)
        if w + cw > tail_budget:
            break
        tail.append(ch)
        w += cw
    tail.reverse()
    return f"{''.join(head)}…{''.join(tail)}"


def _middle_ellipsis_filename(filename: str, max_cols: int = 44) -> str:
    p = Path(str(filename))
    ext = p.suffix
    stem = re.sub(r"\s+", " ", p.stem).strip()
    if _display_width(stem) + _display_width(ext) <= max_cols:
        return f"{stem}{ext}"
    stem_budget = max(10, max_cols - _display_width(ext))
    return f"{_middle_truncate_stem(stem, max_cols=stem_budget)}{ext}"


I18N = {
    "zh": {
        "subtitle": "钢琴音视频 / Performance MIDI → 双轨 Beat-Mapped Sheet MIDI & MusicXML 乐谱",
        "badge_duet": "DuET 乐谱引擎",
        "badge_nolimit": "无时长限制",
        "badge_device": "设备",
        "upload_label": "上传音频 / 视频文件 或 Performance MIDI（支持批量）",
        "use_duet_label": "启用 DuET 乐谱与双轨 Sheet MIDI",
        "use_duet_info": "按真实演奏小节写入 Beats Mapping，保持原起音（不压扁琶音）与原力度，仅分左右手并规整时值",
        "pedal_label": "Sheet MIDI 踏板模式 (CC64)",
        "pedal_original": "原演奏踏板",
        "pedal_score": "DuET 乐谱规整踏板",
        "adv_title": "高级选项 · 乐谱排版与导出",
        "auto_keys": "自动调号 (auto_keys)",
        "auto_spelling": "自动等音拼写 (auto_spelling)",
        "auto_runs": "自动快速音群/倚音 (auto_runs)",
        "auto_gliss": "自动刮奏记号 (auto_gliss)",
        "include_quantized": "额外导出不改 Beats Mapping 的规整化 MIDI (*_quantized.mid)",
        "include_extras": "附带导出原始 120 BPM score.mid 及分析文件 (review / report / notes / npz / frames)",
        "cuda_label": f"启用 CUDA 加速（当前环境：{'可用' if cuda_available else '仅 CPU'}）",
        "convert_btn": "开始转换",
        "clear_btn": "清空",
        "zip_btn": "打包下载全部文件 (ZIP)",
        "idle_headline": "准备就绪 · 上传文件后点击「开始转换」",
        "warn_no_file": "请先上传至少一个音频、视频或 MIDI 文件",
        "prep_headline": "准备处理 {n} 个文件...",
        "processing": "正在处理 {prefix}",
        "finished_one": "已完成 {prefix}",
        "failed_one": "处理出错：{prefix}",
        "done_all": "转换完成 · 共 {ok} 个文件，生成 {cnt} 个输出",
        "done_partial": "部分完成 · 成功 {ok} 个，失败 {fail} 个",
        "done_fail": "转换失败 · {fail} 个文件处理出错",
        "global_progress": "全局进度",
        "elapsed": "已耗时 {s:.1f}s",
        "step1_label": "1. 媒体解码 & Transkun v2 转录",
        "step1_skip": "输入已是 Performance MIDI，直接跳过",
        "step1_wait": "等待开始",
        "step1_run": "Transkun v2 全长转录中（{dur}）...",
        "step2_label": "2. DuET 乐谱分窗推理",
        "step2_wait": "等待开始",
        "step2_skip": "未启用",
        "step2_prep": "准备分窗推理（预计 {w} 个 32s 窗口）...",
        "step2_win": "已完成 {cur}/{tot} 窗口（至 {sec:.0f}s）",
        "step2_done": "{w} 窗口完成 · {t:.1f}s",
        "step3_label": "3. Beats Mapping 速度轨 & 乐谱/MIDI 导出",
        "step3_run": "正在计算 Beats Mapping 与排版 MusicXML...",
        "files_empty_title": "输出文件",
        "files_empty_hint": "转换完成后，乐谱与 MIDI 下载链接会按分类显示在这里",
        "cat_score": "乐谱",
        "cat_midi": "MIDI",
        "cat_other": "其他分析文件",
        "guide_title": "输出文件说明",
        "guide_md": """
- **`*_score.musicxml`**：可直接用 MuseScore / Dorico / Sibelius 打开的钢琴五线谱。
- **`*_score.midi`**：DuET 双轨 Beat-Mapped Sheet MIDI（`staff_0` 右手 / `staff_1` 左手），Track 0 写入逐拍 Beats Mapping 速度轨与拍号，保持原起音、原力度与踏板，仅规整音符长短。
- **`*_performance.mid`**：Transkun v2 原始演奏版 MIDI，完整保留原始微时值、力度与踏板。
- **`*_quantized.mid`**（高级选项）：仅规整音符长短与分左右手、不改 Beats Mapping 的固定 120 BPM 版本。
""",
    },
    "en": {
        "subtitle": "Piano Audio/Video or Performance MIDI → Two-Staff Beat-Mapped Sheet MIDI & MusicXML",
        "badge_duet": "DuET Score Engine",
        "badge_nolimit": "No Duration Limit",
        "badge_device": "Device",
        "upload_label": "Upload Audio / Video or Performance MIDI (Batch Supported)",
        "use_duet_label": "Enable DuET Score & Two-Staff Sheet MIDI",
        "use_duet_info": "Writes per-beat Beats Mapping while preserving original onsets (no arpeggio collapse) and velocities; regularizes note durations & hand split only",
        "pedal_label": "Sheet MIDI Pedal Mode (CC64)",
        "pedal_original": "Original Performance Pedal",
        "pedal_score": "DuET Score-Quantized Pedal",
        "adv_title": "Advanced · Engraving & Export Options",
        "auto_keys": "Auto Key Signatures (auto_keys)",
        "auto_spelling": "Auto Enharmonic Spelling (auto_spelling)",
        "auto_runs": "Auto Runs & Grace Notes (auto_runs)",
        "auto_gliss": "Auto Glissando (auto_gliss)",
        "include_quantized": "Also export non-beat-mapped quantized MIDI (*_quantized.mid)",
        "include_extras": "Also export raw 120 BPM score.mid & analysis files (review / report / notes / npz / frames)",
        "cuda_label": f"Enable CUDA Acceleration ({'Available' if cuda_available else 'CPU Only'})",
        "convert_btn": "Convert",
        "clear_btn": "Clear",
        "zip_btn": "Download All (ZIP)",
        "idle_headline": "Ready · Upload files and click Convert",
        "warn_no_file": "Please upload at least one audio, video, or MIDI file",
        "prep_headline": "Preparing {n} file(s)...",
        "processing": "Processing {prefix}",
        "finished_one": "Completed {prefix}",
        "failed_one": "Error: {prefix}",
        "done_all": "Done · {ok} file(s) processed, {cnt} output(s) ready",
        "done_partial": "Partially done · {ok} succeeded, {fail} failed",
        "done_fail": "Failed · {fail} file(s) failed",
        "global_progress": "Overall Progress",
        "elapsed": "Elapsed {s:.1f}s",
        "step1_label": "1. Media Decode & Transkun v2 Transcription",
        "step1_skip": "Input is Performance MIDI, skipped",
        "step1_wait": "Pending",
        "step1_run": "Running Transkun v2 ({dur})...",
        "step2_label": "2. DuET Windowed Score Inference",
        "step2_wait": "Pending",
        "step2_skip": "Disabled",
        "step2_prep": "Preparing (~{w} × 32s windows)...",
        "step2_win": "Completed {cur}/{tot} windows (up to {sec:.0f}s)",
        "step2_done": "{w} windows done · {t:.1f}s",
        "step3_label": "3. Beats Mapping & Score / MIDI Export",
        "step3_run": "Computing Beats Mapping & engraving MusicXML...",
        "files_empty_title": "Outputs",
        "files_empty_hint": "Sheet music and MIDI download links will appear here grouped by category",
        "cat_score": "Sheet Music",
        "cat_midi": "MIDI",
        "cat_other": "Analysis Files",
        "guide_title": "Output File Guide",
        "guide_md": """
- **`*_score.musicxml`**: Readable piano sheet music ready for MuseScore / Dorico / Sibelius.
- **`*_score.midi`**: Two-staff Beat-Mapped Sheet MIDI (`staff_0` RH / `staff_1` LH) with per-beat tempo map, preserving original onsets, velocities, and pedal while regularizing note durations.
- **`*_performance.mid`**: Raw Transkun v2 performance MIDI preserving exact expressive timing, velocity, and pedal.
- **`*_quantized.mid`** (Advanced): Duration-regularized & hand-split MIDI on a fixed 120 BPM timeline (no Beats Mapping).
""",
    },
}


def _t(lang: str, key: str, **kwargs) -> str:
    text = I18N.get(lang, I18N["zh"]).get(key, I18N["zh"].get(key, key))
    return text.format(**kwargs) if kwargs else text


def _render_header_html(lang: str) -> str:
    device_badge = "CUDA" if cuda_available else "CPU"
    return (
        f'<div class="td-header-left">'
        f'  <h1 class="td-title">Transkun + DuET</h1>'
        f'  <p class="td-subtitle">{html.escape(_t(lang, "subtitle"))}</p>'
        f'  <div class="td-badges">'
        f'    <span class="td-badge">Transkun v2</span>'
        f'    <span class="td-badge">{html.escape(_t(lang, "badge_duet"))}</span>'
        f'    <span class="td-badge">{html.escape(_t(lang, "badge_nolimit"))}</span>'
        f'    <span class="td-badge">{html.escape(_t(lang, "badge_device"))}: {device_badge}</span>'
        f'  </div>'
        f'</div>'
    )


def _cleanup_old_jobs() -> None:
    now = time.time()
    try:
        for child in JOBS_ROOT.iterdir():
            if child.is_dir() and (now - child.stat().st_mtime) > JOB_TTL_SECONDS:
                shutil.rmtree(child, ignore_errors=True)
    except OSError:
        pass


def _create_zip_bundle(file_paths: list[str], job_dir: Path) -> str | None:
    valid_paths = [Path(p) for p in file_paths if os.path.isfile(p)]
    if not valid_paths:
        return None
    zip_path = job_dir / "transkun_duet_outputs.zip"
    used_names: dict[str, int] = {}
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        for path in valid_paths:
            arcname = path.name
            if arcname in used_names:
                used_names[arcname] += 1
                arcname = f"{path.stem}_{used_names[arcname]}{path.suffix}"
            else:
                used_names[arcname] = 1
            zipf.write(path, arcname)
    return str(zip_path)


def _is_recommended_file(name: str) -> bool:
    low = name.lower()
    return (
        low.endswith("_performance.mid")
        or low.endswith("_score.midi")
        or low.endswith("_score.musicxml")
    )


def _render_files_html(file_paths: list[str], lang: str = "zh") -> str:
    """Render categorized clickable download links (Sheet Music / MIDI) with full unwrapped filenames and Recommended badges."""
    valid = [Path(p) for p in (file_paths or []) if os.path.isfile(p)]
    if not valid:
        return (
            f'<div class="td-files-box td-files-empty">'
            f'  <div class="td-files-empty-title">{html.escape(_t(lang, "files_empty_title"))}</div>'
            f'  <div class="td-files-empty-hint">{html.escape(_t(lang, "files_empty_hint"))}</div>'
            f'</div>'
        )

    score_files: list[Path] = []
    midi_files: list[Path] = []
    other_files: list[Path] = []

    for p in valid:
        ext = p.suffix.lower()
        if ext in {".musicxml", ".xml", ".mxl", ".pdf"}:
            score_files.append(p)
        elif ext in {".mid", ".midi"}:
            midi_files.append(p)
        else:
            other_files.append(p)

    # Sort MIDI files so _score.midi and _performance.mid appear first
    def midi_rank(p: Path) -> tuple[int, str]:
        low = p.name.lower()
        if low.endswith("_score.midi"):
            return (0, low)
        if low.endswith("_performance.mid"):
            return (1, low)
        if low.endswith("_quantized.mid"):
            return (2, low)
        return (3, low)

    midi_files.sort(key=midi_rank)

    def build_group(title: str, icon: str, items: list[Path]) -> str:
        if not items:
            return ""
        rows = []
        for p in items:
            abs_str = str(p.resolve())
            href = "/gradio_api/file=" + urllib.parse.quote(abs_str, safe="/:")
            dl_attr = html.escape(p.name, quote=True)
            label = html.escape(p.name)
            rows.append(
                f'<div class="td-file-row">'
                f'  <a class="td-file-link" href="{href}" download="{dl_attr}">{label}</a>'
                f'</div>'
            )
        return (
            f'<div class="td-file-group">'
            f'  <div class="td-file-cat"><span class="td-cat-icon">{icon}</span>{html.escape(title)}</div>'
            f'  <div class="td-file-list">{"".join(rows)}</div>'
            f'</div>'
        )

    sections = [
        build_group(_t(lang, "cat_score"), "🎼", score_files),
        build_group(_t(lang, "cat_midi"), "🎹", midi_files),
        build_group(_t(lang, "cat_other"), "📄", other_files),
    ]
    return '<div class="td-files-box">' + "".join(s for s in sections if s) + "</div>"


def _render_status_html(
    state: str,
    headline: str,
    lang: str = "zh",
    details: list[dict] | None = None,
    *,
    percent: float | None = None,
    elapsed_sec: float | None = None,
    steps: list[dict] | None = None,
) -> str:
    palette = {
        "idle": ("#64748b", "rgba(100,116,139,0.08)"),
        "running": ("#2563eb", "rgba(37,99,235,0.08)"),
        "success": ("#16a34a", "rgba(22,163,74,0.08)"),
        "warn": ("#d97706", "rgba(217,119,6,0.08)"),
        "error": ("#dc2626", "rgba(220,38,38,0.08)"),
    }
    accent, bg = palette.get(state, palette["idle"])

    progress_html = ""
    if percent is not None:
        pct = max(0.0, min(100.0, float(percent)))
        elapsed_str = f" · {_t(lang, 'elapsed', s=elapsed_sec)}" if elapsed_sec is not None else ""
        progress_html = (
            f'<div class="td-prog-wrap">'
            f'  <div class="td-prog-meta">'
            f'    <span>{html.escape(_t(lang, "global_progress"))}</span>'
            f'    <span><strong>{pct:.0f}%</strong>{html.escape(elapsed_str)}</span>'
            f'  </div>'
            f'  <div class="td-prog-track">'
            f'    <div class="td-prog-fill" style="width:{pct:.1f}%;background:{accent};"></div>'
            f'  </div>'
            f'</div>'
        )

    steps_html = ""
    if steps:
        step_rows = []
        for st in steps:
            st_status = st.get("status", "pending")
            label = html.escape(str(st.get("label", "")))
            detail = html.escape(str(st.get("detail", "")))
            if st_status == "done":
                icon = '<span class="td-step-icon td-step-done">✓</span>'
                cls = "td-step-row is-done"
            elif st_status == "active":
                icon = '<span class="td-step-icon td-step-active"></span>'
                cls = "td-step-row is-active"
            elif st_status == "skipped":
                icon = '<span class="td-step-icon td-step-skip">–</span>'
                cls = "td-step-row is-skip"
            elif st_status == "error":
                icon = '<span class="td-step-icon td-step-err">!</span>'
                cls = "td-step-row is-err"
            else:
                icon = '<span class="td-step-icon td-step-pending"></span>'
                cls = "td-step-row is-pending"

            detail_span = f'<span class="td-step-detail">{detail}</span>' if detail else ""
            step_rows.append(
                f'<div class="{cls}">'
                f'  {icon}'
                f'  <div class="td-step-body">'
                f'    <span class="td-step-label">{label}</span>'
                f'    {detail_span}'
                f'  </div>'
                f'</div>'
            )
        steps_html = '<div class="td-steps">' + "".join(step_rows) + "</div>"

    rows_html = ""
    if details:
        items = []
        for d in details:
            raw_name = str(d.get("name", ""))
            name = html.escape(_middle_ellipsis_filename(raw_name, max_cols=46))
            status_ok = d.get("ok", True)
            dot = "#16a34a" if status_ok else "#dc2626"
            meta = html.escape(str(d.get("meta", "")))
            items.append(
                f'<div class="td-item">'
                f'  <div class="td-item-title"><span class="td-dot" style="background:{dot};"></span>{name}</div>'
                f'  <div class="td-item-meta">{meta}</div>'
                f'</div>'
            )
        rows_html = '<div class="td-item-list">' + "".join(items) + "</div>"

    return (
        f'<div class="td-status-card" style="border-left:3px solid {accent};background:{bg};">'
        f'  <div class="td-status-head" style="color:{accent};">{html.escape(headline)}</div>'
        f'  {progress_html}'
        f'  {steps_html}'
        f'  {rows_html}'
        f'</div>'
    )


def _run_batch_worker(
    audio_paths: list[str],
    job_dir: Path,
    options: dict,
    event_q: queue.Queue,
) -> None:
    total_files = len(audio_paths)
    batch_start = time.time()
    all_files: list[str] = []
    details: list[dict] = []

    lang = options["lang"]
    use_cuda = options["use_cuda"]
    use_duet = options["use_duet"]
    pedal_mode = options["pedal_mode"]
    auto_keys = options["auto_keys"]
    auto_spelling = options["auto_spelling"]
    auto_runs = options["auto_runs"]
    auto_gliss = options["auto_gliss"]
    include_quantized_midi = options["include_quantized_midi"]
    include_duet_extras = options["include_duet_extras"]
    device = resolve_device(use_cuda)

    def emit(state: str, headline: str, percent: float, steps: list[dict]):
        event_q.put(
            {
                "type": "progress",
                "state": state,
                "headline": headline,
                "percent": percent,
                "elapsed": time.time() - batch_start,
                "steps": [dict(s) for s in steps],
                "details": list(details),
            }
        )

    for idx, raw_path in enumerate(audio_paths):
        input_path = Path(raw_path)
        full_title = re.sub(r"\s+", " ", input_path.stem).strip() or "piano_score"
        output_stem = _safe_preserve_unicode_filename(full_title, max_bytes=160)
        display_name = _middle_ellipsis_filename(input_path.name, max_cols=40)
        file_prefix = f"[{idx + 1}/{total_files}] {display_name}"
        base_pct = (idx / total_files) * 100.0
        file_span = (1.0 / total_files) * 100.0
        file_start = time.time()
        input_is_midi = is_midi_file(input_path)

        steps = [
            {
                "label": _t(lang, "step1_label"),
                "status": "skipped" if input_is_midi else "pending",
                "detail": _t(lang, "step1_skip") if input_is_midi else _t(lang, "step1_wait"),
            },
            {
                "label": _t(lang, "step2_label"),
                "status": "pending" if use_duet else "skipped",
                "detail": _t(lang, "step2_wait") if use_duet else _t(lang, "step2_skip"),
            },
            {
                "label": _t(lang, "step3_label"),
                "status": "pending" if use_duet else "skipped",
                "detail": _t(lang, "step2_wait") if use_duet else _t(lang, "step2_skip"),
            },
        ]

        try:
            file_work_dir = job_dir / uuid.uuid4().hex[:8]
            file_work_dir.mkdir(parents=True, exist_ok=True)
            result_files: list[str] = []
            summary_parts: list[str] = []
            duration_est = None

            if input_is_midi:
                performance_midi_path = input_path
                summary_parts.append("Performance MIDI")
                try:
                    import mido

                    duration_est = mido.MidiFile(str(input_path)).length
                except Exception:
                    duration_est = None
                if not use_duet:
                    details.append(
                        {
                            "ok": False,
                            "name": input_path.name,
                            "meta": "DuET disabled" if lang == "en" else "未开启 DuET 乐谱转录，已跳过",
                        }
                    )
                    continue
            else:
                duration_est = probe_media_duration(input_path)
                dur_label = f"{duration_est:.1f}s" if duration_est else "..."
                steps[0]["status"] = "active"
                steps[0]["detail"] = _t(lang, "step1_run", dur=dur_label)
                emit("running", _t(lang, "processing", prefix=file_prefix), base_pct + file_span * 0.08, steps)

                t0 = time.time()
                performance_midi_path = file_work_dir / f"{output_stem}_performance.mid"
                perf_info = transcribe_media_to_performance_midi(
                    input_path,
                    performance_midi_path,
                    device=device,
                    model_dir=current_dir / "models",
                )
                result_files.append(str(performance_midi_path))
                duration_est = perf_info["duration_sec"] or duration_est
                t_transkun = time.time() - t0
                note_lbl = "notes" if lang == "en" else "音符"
                steps[0]["status"] = "done"
                steps[0]["detail"] = (
                    f"{duration_est:.1f}s · {perf_info['note_count']} {note_lbl} · {t_transkun:.1f}s"
                    if duration_est
                    else f"{perf_info['note_count']} {note_lbl} · {t_transkun:.1f}s"
                )
                if duration_est:
                    summary_parts.append(f"{duration_est:.1f}s")
                summary_parts.append(f"{perf_info['note_count']} {note_lbl}")
                emit("running", _t(lang, "processing", prefix=file_prefix), base_pct + file_span * 0.42, steps)

            if use_duet:
                est_windows = max(1, int(math.ceil((duration_est or 32.0) / 32.0)))
                steps[1]["status"] = "active"
                steps[1]["detail"] = _t(lang, "step2_prep", w=est_windows)
                emit("running", _t(lang, "processing", prefix=file_prefix), base_pct + file_span * 0.46, steps)
                t_duet_start = time.time()

                def on_duet_window(detail: dict):
                    win_idx = detail.get("index", 0) + 1
                    total_w = max(est_windows, win_idx)
                    start_sec = detail.get("start_seconds", 0.0)
                    frac = 0.46 + 0.40 * min(1.0, win_idx / total_w)
                    steps[1]["status"] = "active"
                    steps[1]["detail"] = _t(lang, "step2_win", cur=win_idx, tot=total_w, sec=start_sec + 32)
                    if win_idx >= total_w:
                        steps[2]["status"] = "active"
                        steps[2]["detail"] = _t(lang, "step3_run")
                    emit("running", _t(lang, "processing", prefix=file_prefix), base_pct + file_span * frac, steps)

                duet_result = run_duet_score_transcription(
                    performance_midi_path,
                    file_work_dir,
                    title=full_title,
                    file_stem=output_stem,
                    device=device,
                    model_id=DEFAULT_DUET_MODEL_ID,
                    auto_keys=auto_keys,
                    auto_spelling=auto_spelling,
                    auto_runs=auto_runs,
                    auto_gliss=auto_gliss,
                    pedal_mode=pedal_mode,
                    include_quantized_midi=include_quantized_midi,
                    include_extra_outputs=include_duet_extras,
                    progress_callback=on_duet_window,
                )
                t_duet = time.time() - t_duet_start
                result_files.extend(duet_result["files"])
                exp_info = duet_result.get("expressive_midi") or {}
                report = duet_result.get("report", {})
                win_count = len(report.get("windows", []))

                steps[1]["status"] = "done"
                steps[1]["detail"] = _t(lang, "step2_done", w=win_count, t=t_duet)
                bpm_txt = f"{exp_info['median_bpm']:.1f} BPM" if exp_info.get("median_bpm") else ""
                sig_txt = exp_info.get("time_signature", "")
                pedal_name = _t(lang, "pedal_original" if pedal_mode == "original" else "pedal_score")
                steps[2]["status"] = "done"
                steps[2]["detail"] = " · ".join(x for x in [sig_txt, bpm_txt, pedal_name] if x)

                if sig_txt:
                    summary_parts.append(sig_txt)
                if bpm_txt:
                    summary_parts.append(bpm_txt)

            elapsed = time.time() - file_start
            summary_parts.append(f"{elapsed:.1f}s")
            all_files.extend(result_files)
            details.append(
                {
                    "ok": True,
                    "name": input_path.name,
                    "meta": " · ".join(summary_parts),
                }
            )
            emit("running", _t(lang, "finished_one", prefix=file_prefix), base_pct + file_span * 0.98, steps)

        except Exception as e:
            traceback.print_exc()
            for st in steps:
                if st["status"] == "active":
                    st["status"] = "error"
                    st["detail"] = str(e)
            details.append(
                {
                    "ok": False,
                    "name": input_path.name,
                    "meta": f"Error: {e}" if lang == "en" else f"转换失败：{e}",
                }
            )
            emit("error", _t(lang, "failed_one", prefix=file_prefix), base_pct + file_span, steps)

    zip_path = _create_zip_bundle(all_files, job_dir) if len(all_files) > 1 else None
    event_q.put(
        {
            "type": "done",
            "all_files": all_files,
            "details": details,
            "zip_path": zip_path,
            "elapsed": time.time() - batch_start,
            "last_steps": steps if total_files == 1 else None,
        }
    )


CUSTOM_CSS = """
.gradio-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
    padding-top: 16px !important;
}
.td-topbar {
    align-items: flex-start !important;
    border-bottom: 1px solid var(--border-color-primary);
    padding-bottom: 12px;
    margin-bottom: 14px;
}
.td-title {
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--body-text-color);
    margin: 0;
}
.td-subtitle {
    font-size: 0.9rem;
    color: var(--body-text-color-subdued);
    margin: 3px 0 8px 0;
}
.td-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}
.td-badge {
    font-size: 0.75rem;
    font-weight: 500;
    padding: 2px 10px;
    border-radius: 999px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary);
    color: var(--body-text-color-subdued);
}
#td-lang-switch {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    display: flex;
    justify-content: flex-end;
}
#td-lang-switch .wrap {
    justify-content: flex-end !important;
    gap: 6px !important;
}
#td-lang-switch label {
    padding: 4px 12px !important;
    font-size: 0.82rem !important;
    border-radius: 999px !important;
}
.td-status-card {
    border-radius: 10px;
    padding: 13px 15px;
    margin-bottom: 10px;
}
.td-status-head {
    font-size: 0.92rem;
    font-weight: 600;
}
.td-prog-wrap {
    margin-top: 10px;
}
.td-prog-meta {
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    color: var(--body-text-color-subdued);
    margin-bottom: 5px;
}
.td-prog-track {
    width: 100%;
    height: 7px;
    border-radius: 999px;
    background: rgba(148,163,184,0.22);
    overflow: hidden;
}
.td-prog-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.25s ease;
}
.td-steps {
    margin-top: 11px;
    display: flex;
    flex-direction: column;
    gap: 7px;
}
.td-step-row {
    display: flex;
    align-items: flex-start;
    gap: 9px;
    font-size: 0.82rem;
    line-height: 1.35;
}
.td-step-icon {
    width: 17px;
    height: 17px;
    border-radius: 50%;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.7rem;
    font-weight: 700;
    flex-shrink: 0;
    margin-top: 1px;
}
.td-step-done { background: #16a34a; color: #fff; }
.td-step-active { background: #2563eb; box-shadow: 0 0 0 4px rgba(37,99,235,0.22); }
.td-step-pending { border: 1.5px solid rgba(148,163,184,0.7); background: transparent; }
.td-step-skip { background: rgba(148,163,184,0.25); color: var(--body-text-color-subdued); }
.td-step-err { background: #dc2626; color: #fff; }
.td-step-body { display: flex; flex-direction: column; min-width: 0; }
.td-step-label { font-weight: 600; color: var(--body-text-color); }
.td-step-row.is-pending .td-step-label,
.td-step-row.is-skip .td-step-label { font-weight: 500; color: var(--body-text-color-subdued); }
.td-step-detail { font-size: 0.76rem; color: var(--body-text-color-subdued); margin-top: 1px; }
.td-item-list { margin-top: 10px; display: flex; flex-direction: column; gap: 6px; }
.td-item { padding-top: 6px; border-top: 1px dashed var(--border-color-primary); }
.td-item-title {
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--body-text-color);
    display: flex;
    align-items: center;
    gap: 6px;
    word-break: break-all;
}
.td-dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
.td-item-meta { font-size: 0.78rem; color: var(--body-text-color-subdued); margin-top: 2px; padding-left: 13px; }

/* Categorized download panel: full unwrapped filenames, highlighted links, Recommended badges */
.td-files-box {
    border: 1px solid var(--border-color-primary);
    border-radius: 12px;
    padding: 14px 16px;
    background: var(--background-fill-primary);
    display: flex;
    flex-direction: column;
    gap: 14px;
}
.td-files-empty {
    text-align: left;
    padding: 18px 16px;
    background: var(--background-fill-secondary);
}
.td-files-empty-title {
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--body-text-color);
}
.td-files-empty-hint {
    font-size: 0.8rem;
    color: var(--body-text-color-subdued);
    margin-top: 4px;
}
.td-file-group {
    display: flex;
    align-items: flex-start;
    gap: 14px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border-color-primary);
}
.td-file-group:last-child {
    padding-bottom: 0;
    border-bottom: none;
}
.td-file-cat {
    width: 84px;
    flex-shrink: 0;
    font-size: 0.82rem;
    font-weight: 700;
    color: var(--body-text-color-subdued);
    padding-top: 4px;
    display: flex;
    align-items: center;
    gap: 5px;
}
.td-cat-icon {
    font-size: 0.95rem;
}
.td-file-list {
    flex: 1;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 8px;
}
.td-file-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 7px;
    line-height: 1.45;
}
.td-file-link {
    color: #2563eb !important;
    font-weight: 600;
    font-size: 0.88rem;
    text-decoration: none !important;
    background: rgba(37, 99, 235, 0.08);
    padding: 4px 10px;
    border-radius: 7px;
    border: 1px solid rgba(37, 99, 235, 0.22);
    word-break: break-all;
    transition: background 0.15s ease, border-color 0.15s ease;
}
.td-file-link:hover {
    background: rgba(37, 99, 235, 0.16);
    border-color: rgba(37, 99, 235, 0.45);
    text-decoration: underline !important;
}
.td-rec-badge {
    font-size: 0.72rem;
    font-weight: 700;
    color: #15803d;
    background: rgba(22, 163, 74, 0.14);
    border: 1px solid rgba(22, 163, 74, 0.30);
    padding: 2px 8px;
    border-radius: 999px;
    flex-shrink: 0;
}
"""


def create_interface():
    theme = gr.themes.Soft(
        primary_hue="blue",
        neutral_hue="slate",
        radius_size=gr.themes.sizes.radius_md,
    )

    with gr.Blocks(
        title="Transkun + DuET — Piano to Score",
        theme=theme,
        css=CUSTOM_CSS,
        delete_cache=(3600, 86400),
    ) as app:
        last_files_state = gr.State([])
        last_status_state = gr.State({"state": "idle", "headline_key": "idle_headline"})

        with gr.Row(elem_classes=["td-topbar"]):
            with gr.Column(scale=5):
                header_html = gr.HTML(value=_render_header_html("zh"))
            with gr.Column(scale=1, min_width=150):
                lang_radio = gr.Radio(
                    choices=[("中文", "zh"), ("EN", "en")],
                    value="zh",
                    show_label=False,
                    container=False,
                    elem_id="td-lang-switch",
                )

        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                input_files = gr.File(
                    label=_t("zh", "upload_label"),
                    file_count="multiple",
                    type="filepath",
                    interactive=True,
                )

                with gr.Group():
                    use_duet = gr.Checkbox(
                        label=_t("zh", "use_duet_label"),
                        info=_t("zh", "use_duet_info"),
                        value=True,
                    )
                    pedal_mode = gr.Radio(
                        choices=[
                            (_t("zh", "pedal_original"), "original"),
                            (_t("zh", "pedal_score"), "score"),
                        ],
                        value="original",
                        label=_t("zh", "pedal_label"),
                    )

                with gr.Accordion(_t("zh", "adv_title"), open=False) as adv_accordion:
                    with gr.Row():
                        auto_keys = gr.Checkbox(label=_t("zh", "auto_keys"), value=True)
                        auto_spelling = gr.Checkbox(label=_t("zh", "auto_spelling"), value=True)
                    with gr.Row():
                        auto_runs = gr.Checkbox(label=_t("zh", "auto_runs"), value=True)
                        auto_gliss = gr.Checkbox(label=_t("zh", "auto_gliss"), value=True)
                    include_quantized_midi = gr.Checkbox(
                        label=_t("zh", "include_quantized"),
                        value=False,
                    )
                    include_duet_extras = gr.Checkbox(
                        label=_t("zh", "include_extras"),
                        value=False,
                    )
                    use_cuda = gr.Checkbox(
                        label=_t("zh", "cuda_label"),
                        value=cuda_available,
                        interactive=cuda_available,
                    )

                with gr.Row():
                    convert_btn = gr.Button(_t("zh", "convert_btn"), variant="primary", scale=4)
                    clear_btn = gr.Button(_t("zh", "clear_btn"), variant="secondary", scale=1)

            with gr.Column(scale=5):
                status_html = gr.HTML(
                    value=_render_status_html("idle", _t("zh", "idle_headline"), lang="zh")
                )
                files_html = gr.HTML(value=_render_files_html([], lang="zh"))
                download_zip_btn = gr.DownloadButton(
                    label=_t("zh", "zip_btn"),
                    variant="secondary",
                    visible=False,
                )

        with gr.Accordion(_t("zh", "guide_title"), open=False) as guide_accordion:
            guide_md = gr.Markdown(_t("zh", "guide_md"))

        def on_switch_lang(lang, cur_files, cur_pedal, cur_status):
            status_out = gr.update()
            if isinstance(cur_status, dict) and cur_status.get("state") == "idle":
                status_out = _render_status_html("idle", _t(lang, "idle_headline"), lang=lang)
            return (
                _render_header_html(lang),
                gr.update(label=_t(lang, "upload_label")),
                gr.update(label=_t(lang, "use_duet_label"), info=_t(lang, "use_duet_info")),
                gr.update(
                    label=_t(lang, "pedal_label"),
                    choices=[
                        (_t(lang, "pedal_original"), "original"),
                        (_t(lang, "pedal_score"), "score"),
                    ],
                    value=cur_pedal,
                ),
                gr.update(label=_t(lang, "adv_title")),
                gr.update(label=_t(lang, "auto_keys")),
                gr.update(label=_t(lang, "auto_spelling")),
                gr.update(label=_t(lang, "auto_runs")),
                gr.update(label=_t(lang, "auto_gliss")),
                gr.update(label=_t(lang, "include_quantized")),
                gr.update(label=_t(lang, "include_extras")),
                gr.update(label=_t(lang, "cuda_label")),
                gr.update(value=_t(lang, "convert_btn")),
                gr.update(value=_t(lang, "clear_btn")),
                status_out,
                _render_files_html(cur_files or [], lang=lang),
                gr.update(label=_t(lang, "zip_btn")),
                gr.update(label=_t(lang, "guide_title")),
                _t(lang, "guide_md"),
            )

        lang_radio.change(
            fn=on_switch_lang,
            inputs=[lang_radio, last_files_state, pedal_mode, last_status_state],
            outputs=[
                header_html,
                input_files,
                use_duet,
                pedal_mode,
                adv_accordion,
                auto_keys,
                auto_spelling,
                auto_runs,
                auto_gliss,
                include_quantized_midi,
                include_duet_extras,
                use_cuda,
                convert_btn,
                clear_btn,
                status_html,
                files_html,
                download_zip_btn,
                guide_accordion,
                guide_md,
            ],
            show_progress="hidden",
        )

        def on_toggle_duet(enabled):
            return gr.update(interactive=bool(enabled))

        use_duet.change(
            fn=on_toggle_duet,
            inputs=[use_duet],
            outputs=[pedal_mode],
            show_progress="hidden",
        )

        def on_convert(
            audio_paths,
            lang,
            use_cuda_val,
            use_duet_val,
            pedal_mode_val,
            auto_keys_val,
            auto_spelling_val,
            auto_runs_val,
            auto_gliss_val,
            include_quantized_val,
            include_extras_val,
        ):
            if not audio_paths:
                yield (
                    _render_status_html("warn", _t(lang, "warn_no_file"), lang=lang),
                    _render_files_html([], lang=lang),
                    gr.update(visible=False, value=None),
                    [],
                    {"state": "warn"},
                )
                return

            _cleanup_old_jobs()
            job_dir = JOBS_ROOT / uuid.uuid4().hex
            job_dir.mkdir(parents=True, exist_ok=True)

            event_q: queue.Queue = queue.Queue()
            options = {
                "lang": lang,
                "use_cuda": use_cuda_val,
                "use_duet": use_duet_val,
                "pedal_mode": pedal_mode_val,
                "auto_keys": auto_keys_val,
                "auto_spelling": auto_spelling_val,
                "auto_runs": auto_runs_val,
                "auto_gliss": auto_gliss_val,
                "include_quantized_midi": include_quantized_val,
                "include_duet_extras": include_extras_val,
            }
            worker = threading.Thread(
                target=_run_batch_worker,
                args=(list(audio_paths), job_dir, options, event_q),
                daemon=True,
            )
            worker.start()

            yield (
                _render_status_html(
                    "running",
                    _t(lang, "prep_headline", n=len(audio_paths)),
                    lang=lang,
                    percent=2.0,
                    elapsed_sec=0.0,
                ),
                _render_files_html([], lang=lang),
                gr.update(visible=False, value=None),
                [],
                {"state": "running"},
            )

            while True:
                ev = event_q.get()
                if ev["type"] == "progress":
                    yield (
                        _render_status_html(
                            ev["state"],
                            ev["headline"],
                            lang=lang,
                            details=ev["details"] if ev["details"] else None,
                            percent=ev["percent"],
                            elapsed_sec=ev["elapsed"],
                            steps=ev["steps"],
                        ),
                        gr.update(),
                        gr.update(visible=False, value=None),
                        gr.update(),
                        {"state": "running"},
                    )
                elif ev["type"] == "done":
                    all_files = ev["all_files"]
                    details = ev["details"]
                    total_files = len(audio_paths)
                    ok_count = sum(1 for d in details if d["ok"])
                    fail_count = total_files - ok_count
                    if ok_count == total_files:
                        state = "success"
                        headline = _t(lang, "done_all", ok=ok_count, cnt=len(all_files))
                    elif ok_count > 0:
                        state = "warn"
                        headline = _t(lang, "done_partial", ok=ok_count, fail=fail_count)
                    else:
                        state = "error"
                        headline = _t(lang, "done_fail", fail=fail_count)

                    zip_path = ev["zip_path"]
                    zip_update = (
                        gr.update(value=zip_path, visible=True, label=_t(lang, "zip_btn"))
                        if zip_path
                        else gr.update(value=None, visible=False)
                    )
                    yield (
                        _render_status_html(
                            state,
                            headline,
                            lang=lang,
                            details=details,
                            percent=100.0,
                            elapsed_sec=ev["elapsed"],
                            steps=ev.get("last_steps"),
                        ),
                        _render_files_html(all_files, lang=lang),
                        zip_update,
                        all_files,
                        {"state": state},
                    )
                    break

        def on_clear(lang):
            return (
                None,
                _render_status_html("idle", _t(lang, "idle_headline"), lang=lang),
                _render_files_html([], lang=lang),
                gr.update(value=None, visible=False),
                [],
                {"state": "idle"},
            )

        convert_btn.click(
            fn=on_convert,
            inputs=[
                input_files,
                lang_radio,
                use_cuda,
                use_duet,
                pedal_mode,
                auto_keys,
                auto_spelling,
                auto_runs,
                auto_gliss,
                include_quantized_midi,
                include_duet_extras,
            ],
            outputs=[status_html, files_html, download_zip_btn, last_files_state, last_status_state],
            concurrency_limit=1,
            show_progress="hidden",
            api_name="transcribe",
        )

        clear_btn.click(
            fn=on_clear,
            inputs=[lang_radio],
            outputs=[input_files, status_html, files_html, download_zip_btn, last_files_state, last_status_state],
            show_progress="hidden",
        )

    return app


def main():
    app = create_interface()
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    default_host = "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"
    server_name = os.environ.get("GRADIO_SERVER_NAME", default_host)
    inbrowser = (
        False
        if os.environ.get("SPACE_ID")
        else os.environ.get("GRADIO_INBROWSER", "1").lower() not in {"0", "false", "no"}
    )
    app.queue(max_size=8).launch(
        server_name=server_name,
        server_port=port,
        share=False,
        inbrowser=inbrowser,
        allowed_paths=[str(JOBS_ROOT)],
    )


if __name__ == "__main__":
    main()
