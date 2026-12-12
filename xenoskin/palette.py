"""palette.py — цветовые утилиты и приближённая колориметрия.

Спектр -> RGB делается тремя гауссовыми «колбочками» (центры 565/535/445 нм)
с нормировкой на белую точку равной энергии и гаммой 1/2.2. Это осознанное
упрощение (не полные функции CIE 1931) — подробности и ограничения см.
docs/METHODOLOGY.md.
"""
from __future__ import annotations

import numpy as np

GAMMA = 2.2


def _cone(wl_nm: np.ndarray, center: float, width: float) -> np.ndarray:
    return np.exp(-0.5 * ((wl_nm - center) / width) ** 2)


def spectrum_to_rgb(spectrum: np.ndarray, wl_nm: np.ndarray) -> np.ndarray:
    """Спектр (относительные единицы) -> RGB 0..1.

    Отклик трёх «колбочек» нормируется на отклик идеально белой поверхности
    (равная энергия) — так абсолютная яркость отражения сохраняется: тёмная
    кожа даёт тёмный цвет, светлая — светлый. Гамма 1/2.2 (sRGB).
    """
    vis = (wl_nm >= 380.0) & (wl_nm <= 750.0)
    if not np.any(vis) or float(np.max(spectrum[vis])) <= 0:
        return np.array([0.5, 0.5, 0.5])
    s = np.asarray(spectrum, dtype=float)[vis]
    w = wl_nm[vis]

    rho = _cone(w, 565.0, 33.0)
    gamma = _cone(w, 535.0, 28.0)
    beta = _cone(w, 445.0, 38.0)
    rho = rho / rho.mean()
    gamma = gamma / gamma.mean()
    beta = beta / beta.mean()

    tz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    resp = np.array([tz(s * rho, w), tz(s * gamma, w), tz(s * beta, w)])
    white = np.array([tz(rho, w), tz(gamma, w), tz(beta, w)])
    rgb = np.clip(resp / np.maximum(white, 1e-12), 0.0, 1.0) ** (1.0 / GAMMA)
    return rgb


def wavelength_to_rgb(wl_nm: float) -> np.ndarray:
    """Приближение «длина волны -> цвет» (алгоритм Д. Брутона), для 380–780 нм.

    Служебная функция для иллюстраций: у точных длин волн вне диапазона
    возвращает чёрный.
    """
    wl = float(wl_nm)
    r = g = b = 0.0
    if 380 <= wl < 440:
        r, g, b = -(wl - 440) / 60.0, 0.0, 1.0
    elif 440 <= wl < 490:
        r, g, b = 0.0, (wl - 440) / 50.0, 1.0
    elif 490 <= wl < 510:
        r, g, b = 0.0, 1.0, -(wl - 510) / 20.0
    elif 510 <= wl < 580:
        r, g, b = (wl - 510) / 70.0, 1.0, 0.0
    elif 580 <= wl < 645:
        r, g, b = 1.0, -(wl - 645) / 65.0, 0.0
    elif 645 <= wl <= 780:
        r, g, b = 1.0, 0.0, 0.0
    factor = 1.0
    if 380 <= wl < 420:
        factor = 0.3 + 0.7 * (wl - 380) / 40.0
    elif 700 < wl <= 780:
        factor = 0.3 + 0.7 * (780 - wl) / 80.0
    elif not (380 <= wl <= 780):
        factor = 0.0
    rgb = np.clip(np.array([r, g, b]) * factor, 0.0, 1.0) ** (1.0 / GAMMA)
    return rgb


def rgb_to_hex(rgb) -> str:
    return "#%02X%02X%02X" % tuple(int(round(255 * float(c))) for c in np.clip(rgb, 0, 1))


def hex_to_rgb(s: str) -> np.ndarray:
    s = str(s).lstrip("#")
    return np.array([int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=float)


def mix(a, b, t: float) -> np.ndarray:
    """Линейная смесь двух цветов: a*(1-t) + b*t."""
    return np.asarray(a, dtype=float) * (1.0 - t) + np.asarray(b, dtype=float) * t


def shade(rgb, factor: float) -> np.ndarray:
    """Осветление/затемнение цвета множителем."""
    return np.clip(np.asarray(rgb, dtype=float) * factor, 0.0, 1.0)
