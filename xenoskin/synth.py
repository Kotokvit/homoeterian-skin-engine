"""synth.py — синтетические тестовые материалы (без внешних файлов).

Используется демо-режимом и тестами: «человеческое» фото с диапазоном кожи,
видео с движущейся заслонкой и WAV-звук для проверки mux-политики
«ровно одна аудиодорожка».
"""
from __future__ import annotations

import os
import subprocess
import wave

import numpy as np


def synth_photo(w: int = 960, h: int = 640, seed: int = 7) -> np.ndarray:
    """Синтетическое «человеческое» фото RGB float01: кожа (0.85, 0.71, 0.60)
    с мягкими градиентами и шумом; сверху серая полоса-фон."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    img[..., 0] = 0.85 + 0.04 * np.sin(xx / 60.0)
    img[..., 1] = 0.71 + 0.04 * np.cos(yy / 70.0)
    img[..., 2] = 0.60 + 0.04 * np.sin((xx + yy) / 90.0)
    img += rng.normal(0.0, 0.015, img.shape).astype(np.float32)
    img[:80] = 0.47
    return np.clip(img, 0.0, 1.0)


def synth_wav(path: str, seconds: float = 2.0, freq: float = 440.0, rate: int = 22050) -> str:
    """Синтез WAV: синусоида 440 Гц (stdlib wave, без внешних зависимостей)."""
    n = int(rate * seconds)
    t = np.arange(n) / rate
    data = (0.4 * np.sin(2.0 * np.pi * freq * t) * 32767).astype("<i2")
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(data.tobytes())
    return path


def synth_video_with_audio(path, frames=36, w=320, h=240, fps=12.0, seed=5,
                           with_audio=True) -> str:
    """Видео: кожа + серая полоса сверху + движущаяся серая заслонка + шум сенсора.
    Со звуком (WAV mux) или без — для тестов обеих веток."""
    rng = np.random.default_rng(seed)
    tmp = str(path) + ".tmp.mp4"
    wav = str(path) + ".tmp.wav"
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
           "-pix_fmt", "yuv420p", tmp]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    base = synth_photo(w, h, seed=seed)
    for i in range(frames):
        f = base.copy()
        f[:60] = 0.45
        x0 = int((i / max(frames, 1)) * max(w - 60, 1))
        f[100:160, x0:x0 + 60] = 0.35
        f = f + rng.normal(0.0, 0.004, f.shape).astype(np.float32)
        frame = (np.clip(f, 0.0, 1.0) * 255).astype(np.uint8)
        proc.stdin.write(np.ascontiguousarray(frame[..., ::-1]).tobytes())
    proc.stdin.close()
    proc.wait()
    synth_wav(wav, seconds=max(1.0, frames / fps))
    if with_audio:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-i", wav,
                        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                        "-shortest", str(path)], check=True)
        os.remove(tmp)
    else:
        os.replace(tmp, str(path))
    os.remove(wav)
    return str(path)
