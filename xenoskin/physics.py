"""physics.py — астрономический и геологический блок движка.

Переводит параметры звезды, орбиты, атмосферы и грунта в:
  * спектр света у поверхности планеты (200–1400 нм, нормированные единицы);
  * фактор инсоляции (полный поток относительно Земли);
  * фактор УФ (доза 280–315 нм у поверхности относительно земного эталона);
  * цвет родного освещения и цвет грунта (минеральная палитра).

Формулы: Планка (чёрное тело), Вина, Стефана–Больцмана (через масштаб
R²/d²), релеевское рассеяние ~λ⁻⁴, ангстрём-мутность ~λ⁻¹·³, аппроксимация
озоновых полос гауссианами. Атмосферная модель — упрощение, см.
docs/METHODOLOGY.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .palette import spectrum_to_rgb, rgb_to_hex

# --- константы ---
H_PLANCK = 6.62607015e-34      # Дж·с
C_LIGHT = 2.99792458e8         # м/с
K_BOLTZ = 1.380649e-23         # Дж/К
T_SUN = 5772.0                 # эффективная температура Солнца, K

WL_MIN, WL_MAX, WL_STEP = 200.0, 1400.0, 2.0

trapz = getattr(np, "trapezoid", np.trapz)  # совместимость numpy 1.x/2.x


@dataclass
class Atmosphere:
    pressure_atm: float = 1.0
    o2_fraction: float = 0.21
    co2_fraction: float = 0.0004
    ozone_factor: float = 1.0      # 1.0 = земной озоновый экран
    haze_optical_depth: float = 0.08
    airmass: float = 1.0


@dataclass
class EnvironmentInputs:
    teff_k: float = 5772.0
    radius_solar: float = 1.0
    distance_au: float = 1.0
    gravity_g: float = 1.0
    day_hours: float = 24.0
    atmosphere: Atmosphere = field(default_factory=Atmosphere)
    minerals: dict = field(default_factory=lambda: {"basalt": 1.0})
    uv_exposure_modifier: float = 1.0


# Минеральная палитра грунта: имя -> (RGB 0..1, альбедо)
MINERAL_PALETTE = {
    "basalt":          ((0.33, 0.32, 0.35), 0.10),
    "hematite":        ((0.66, 0.33, 0.20), 0.18),
    "olivine":         ((0.43, 0.52, 0.29), 0.16),
    "feldspar":        ((0.77, 0.74, 0.67), 0.35),
    "iron_oxide_sand": ((0.78, 0.48, 0.24), 0.24),
    "carbonate":       ((0.82, 0.81, 0.75), 0.45),
    "graphite_shale":  ((0.24, 0.23, 0.24), 0.06),
    "sulfur_deposit":  ((0.87, 0.77, 0.35), 0.32),
    "clay":            ((0.68, 0.55, 0.42), 0.26),
    "salt_crust":      ((0.90, 0.90, 0.88), 0.55),
}


def wavelength_grid() -> np.ndarray:
    return np.arange(WL_MIN, WL_MAX + 1e-9, WL_STEP)


def blackbody_radiance(teff_k: float, wl_nm: np.ndarray) -> np.ndarray:
    """Спектральная яркость абсолютно чёрного тела (закон Планка), отн. единицы.

    B(λ, T) = 2hc²/λ⁵ / (exp(hc/λkT) − 1); λ в метрах внутри функции.
    """
    wl_m = np.asarray(wl_nm, dtype=float) * 1e-9
    x = (H_PLANCK * C_LIGHT) / (wl_m * K_BOLTZ * float(teff_k))
    e = np.exp(np.clip(x, -700, 700))
    return (2.0 * H_PLANCK * C_LIGHT ** 2) / (wl_m ** 5 * (e - 1.0))


def peak_wavelength(teff_k: float) -> float:
    """Закон смещения Вина: λ_max = b / T, b = 2.897771955e6 нм·К."""
    return 2.897771955e6 / float(teff_k)


def atmospheric_transmission(wl_nm: np.ndarray, atm: Atmosphere) -> np.ndarray:
    """Пропускание атмосферы (упрощённая полосовая модель)."""
    # Рэлей ~ (550/λ)^4, масштаб по давлению
    tau_ray = 0.087 * atm.pressure_atm * (550.0 / wl_nm) ** 4
    # Озон: Хартли (240–310) + Хаггинс (310–350) + слабый Шаппюи (видимый)
    g = lambda c, w, a: a * np.exp(-0.5 * ((wl_nm - c) / w) ** 2)
    tau_o3 = atm.ozone_factor * (g(255.0, 30.0, 3.2) + g(325.0, 25.0, 0.5) + g(600.0, 70.0, 0.05))
    # Аэрозоль/мгла: ангстрём-мутность с показателем ~1.3
    tau_haze = atm.haze_optical_depth * (550.0 / wl_nm) ** 1.3
    tau = (tau_ray + tau_o3 + tau_haze) * atm.airmass
    return np.exp(-np.clip(tau, 0.0, 50.0))


@dataclass
class Environment:
    """Рассчитанная среда мира: спектры, факторы, цвета."""
    inputs: EnvironmentInputs
    wl: np.ndarray                    # сетка длин волн, нм
    surface_spectrum: np.ndarray      # спектр у поверхности (нормирован к максимуму)
    insolation_factor: float          # полный поток относительно Земли
    uv_factor: float                  # доза UV-B (280–315 нм) относительно Земли
    ambient_rgb: np.ndarray           # цвет родного освещения
    dust_rgb: np.ndarray              # цвет грунта
    mean_albedo: float                # среднее альбедо грунта
    peak_wl_nm: float                 # пик излучения звезды (Вин)
    centroid_wl_nm: float             # центроид видимого спектра
    warmth: float                     # 0..1: насколько свет «тёплый» (R-B)
    mineral_fractions: dict           # нормированные доли минералов

    @property
    def ambient_hex(self) -> str:
        return rgb_to_hex(self.ambient_rgb)

    @property
    def dust_hex(self) -> str:
        return rgb_to_hex(self.dust_rgb)


def build_environment(inp: EnvironmentInputs) -> Environment:
    """Главная функция блока: EnvironmentInputs -> Environment."""
    wl = wavelength_grid()

    # --- свет звезды на орбите: R²/d² масштаб (Стефан–Больцман) ---
    star = blackbody_radiance(inp.teff_k, wl)
    top_planet = star * (inp.radius_solar ** 2) / (inp.distance_au ** 2)
    top_earth = blackbody_radiance(T_SUN, wl)
    insolation = float(trapz(top_planet, wl) / trapz(top_earth, wl))

    # --- атмосфера ---
    trans_planet = atmospheric_transmission(wl, inp.atmosphere)
    trans_earth = atmospheric_transmission(wl, Atmosphere())
    surf_planet = top_planet * trans_planet
    surf_earth = top_earth * trans_earth

    # --- УФ-фактор: интеграл 280–315 нм у поверхности, планета / Земля ---
    uvb = (wl >= 280.0) & (wl <= 315.0)
    uv_base = float(trapz(surf_planet[uvb], wl[uvb])
                    / max(trapz(surf_earth[uvb], wl[uvb]), 1e-30))
    uv_factor = uv_base * inp.uv_exposure_modifier

    surface_norm = surf_planet / max(float(surf_planet.max()), 1e-30)
    ambient_rgb = spectrum_to_rgb(surface_norm, wl)

    # --- центроид видимого спектра и «теплота» света ---
    vis = (wl >= 380.0) & (wl <= 750.0)
    s_vis = surface_norm[vis]
    centroid = float(trapz(wl[vis] * s_vis, wl[vis]) / max(trapz(s_vis, wl[vis]), 1e-30))
    warmth = float(np.clip(float(ambient_rgb[0] - ambient_rgb[2]), 0.0, 1.0))

    # --- грунт: смесь минеральной палитры ---
    fr = {k: float(v) for k, v in inp.minerals.items() if k in MINERAL_PALETTE}
    unknown = sorted(set(inp.minerals) - set(fr))
    if unknown:
        print(f"[xenoskin][warn] неизвестные минералы пропущены: {unknown}; "
              f"доступны: {sorted(MINERAL_PALETTE)}")
    total = sum(fr.values()) or 1.0
    fr = {k: v / total for k, v in fr.items()}
    dust_rgb = np.zeros(3)
    albedo = 0.0
    for k, v in fr.items():
        rgb_k, alb_k = MINERAL_PALETTE[k]
        dust_rgb = dust_rgb + v * np.asarray(rgb_k, dtype=float)
        albedo += v * alb_k
    if not fr:
        dust_rgb = np.array([0.4, 0.35, 0.30])
        albedo = 0.15

    return Environment(
        inputs=inp, wl=wl, surface_spectrum=surface_norm,
        insolation_factor=insolation, uv_factor=uv_factor,
        ambient_rgb=ambient_rgb, dust_rgb=dust_rgb, mean_albedo=albedo,
        peak_wl_nm=peak_wavelength(inp.teff_k), centroid_wl_nm=centroid,
        warmth=warmth, mineral_fractions=fr,
    )
