"""video.py — авторедактор кожи на видео.

Особенности:
  * покадровый перенос через ffmpeg-конвейер (libx264, без деградации звука);
  * EMA-стабилизация тона кожи (скользящая медиана хромы, альфа 0.1) —
    чтобы тон не «плавал» от кадра к кадру;
  * «дышащая» текстура: кроссфейд двух полей шума (период ~3 с) — шум
    не выглядит как грязь, приклеенная к объективу;
  * звук: ровно одна аудиодорожка на выходе (копия из источника), верификация
    ffprobe. Если у источника звука нет — на выходе тишина.
"""
from __future__ import annotations

import os
import subprocess

import numpy as np
import cv2

from .palette import hex_to_rgb
from .retouch import skin_mask, target_abL, skin_chroma_stats, apply_remap, make_texture_fields


def _ffprobe_audio_streams(path) -> int:
    """Сколько аудиопотоков в файле (0, если ffprobe недоступен)."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "a",
           "-show_entries", "stream=index", "-of", "csv=p=0", str(path)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
        return len([ln for ln in out.splitlines() if ln.strip()])
    except Exception:
        return 0


def retouch_video(in_path, out_path, spec_dict, strength=1.0, keep_audio=True,
                  texture_strength=0.8, sheen_strength=0.7, seed=1408,
                  fps_override=None) -> dict:
    """Обработать видео: покадровый перенос кожи. Возвращает сводку."""
    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise IOError(f"не удалось открыть {in_path}")
    fps = float(fps_override or cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tmp_video = str(out_path) + ".tmp_video.mp4"

    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", f"{fps:.6f}", "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-pix_fmt", "yuv420p", tmp_video]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    tgt = target_abL(hex_to_rgb(spec_dict["color"]["canonical_hex"]))
    ema = None
    fields_a = make_texture_fields((h, w), spec_dict, seed)
    fields_b = make_texture_fields((h, w), spec_dict, seed + 977)
    period = max(30.0, fps * 3.0)  # период «дыхания» текстуры ~3 секунды
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb01 = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mask = skin_mask(rgb01)
        stats = skin_chroma_stats(rgb01, mask)
        ema = stats if ema is None else tuple(0.9 * e + 0.1 * s for e, s in zip(ema, stats))
        ph = 0.5 + 0.5 * np.cos(2.0 * np.pi * (i % period) / period)
        fields = {k: ph * fields_a[k] + (1.0 - ph) * fields_b[k] for k in fields_a}
        out_rgb = apply_remap(rgb01, mask, tgt, ema, spec_dict, strength=strength,
                              keep_l=0.85, texture_strength=texture_strength,
                              sheen_strength=sheen_strength, fields=fields)
        frame_out = (np.clip(out_rgb, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)
        proc.stdin.write(np.ascontiguousarray(cv2.cvtColor(frame_out, cv2.COLOR_RGB2BGR)).tobytes())
        i += 1
    cap.release()
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0 or i == 0:
        raise RuntimeError(f"ffmpeg вернул код {rc}; кадров обработано: {i}")

    # звук: ровно одна аудиодорожка или тишина
    src_audio = _ffprobe_audio_streams(in_path)
    if keep_audio and src_audio > 0:
        cmd2 = ["ffmpeg", "-y", "-loglevel", "error",
                "-i", tmp_video, "-i", str(in_path),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_path)]
        subprocess.run(cmd2, check=True)
        os.remove(tmp_video)
    else:
        os.replace(tmp_video, str(out_path))

    n_audio = _ffprobe_audio_streams(out_path)
    return {"frames": i, "audio_streams_out": n_audio,
            "size_px": (w, h), "fps": round(fps, 3),
            "source_audio_streams": src_audio}
