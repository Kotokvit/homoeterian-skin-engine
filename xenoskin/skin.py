"""skin.py — биологический блок: параметры среды -> структура кожи.

Все соответствия «драйвер среды -> отклик кожи» — параметризованные гипотезы
с константами в начале модуля; они правятся под канон. Полный список правил
и ограничений — docs/METHODOLOGY.md.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np

from .palette import mix, rgb_to_hex, shade, spectrum_to_rgb

# --- биологические коэффициенты (тюнинг под канон) ---
MELANIN_BASE = 0.08      # минимальный меланин-аналог при нулевом УФ
MELANIN_UV_GAIN = 0.60   # чувствительность меланина к УФ-фактору
MELANIN_UV_POWER = 0.7   # степенной отклик (насыщение при высоких дозах)
MELANIN_MAX = 0.95
PHEO_WARMTH_GAIN = 0.38  # тёплые пигменты под тёплым светом
PHEO_UV_PENALTY = 0.22   # жёсткий УФ вымывает светлые пигменты
CAROTENOID_VEG_GAIN = 240.0  # ppm каротиноидов от «растительной» минералогии
UVB_LOW, UVB_HIGH = 0.10, 0.16  # пороги O2: железная/смешанная/медная кровь


@dataclass
class SkinSpec:
    """Полная спецификация кожи вида (машиночитаемая)."""
    species_name: str
    pigments: dict        # доли/концентрации пигментов
    layers: dict          # толщины слоёв (мкм/мм)
    texture: dict         # параметры текстуры (поры, мозаика, гребни, блеск)
    color: dict           # палитра hex: канон / родной свет / подтон / блик / SSS
    adaptive_tint: dict   # суточный диапазон тона
    traits: list          # человеко- и ИИ-читаемые черты
    env_summary: dict     # эхо входных параметров мира
    reflectance: dict     # кривая отражательной способности (списки)
    notes: str = ""


def spec_to_dict(spec: SkinSpec) -> dict:
    return asdict(spec)


def spec_from_dict(d: dict) -> SkinSpec:
    return SkinSpec(**d)


def build_skin_spec(env, species_name: str = "Homoeterian", seed: int = 1408) -> SkinSpec:
    """Environment -> SkinSpec. Детерминировано (seed влияет только на шум,
    биология — полностью параметрическая)."""
    inp = env.inputs
    uv = env.uv_factor
    warmth = env.warmth
    o2 = inp.atmosphere.o2_fraction
    g = inp.gravity_g
    day = inp.day_hours

    # 1) Меланин-аналог: степенной отклик на УФ-дозу
    mel = float(np.clip(MELANIN_BASE + MELANIN_UV_GAIN * (max(uv, 0.0) ** MELANIN_UV_POWER),
                        0.0, MELANIN_MAX))
    # 2) Феомеланин-аналог: тёплые пигменты под тёплым светом, вымываются жёстким УФ
    pheo = float(np.clip(0.18 + PHEO_WARMTH_GAIN * warmth - PHEO_UV_PENALTY * min(uv, 2.0),
                         0.02, 0.80))
    # 3) Каротиноиды: диет-прокси по «растительной» минералогии грунта
    veg = sum(env.mineral_fractions.get(m, 0.0)
              for m in ("olivine", "carbonate", "sulfur_deposit", "clay"))
    caro = float(np.clip(30.0 + CAROTENOID_VEG_GAIN * veg * min(env.insolation_factor, 1.4),
                         10.0, 400.0))
    # 4) Кровь: железная (тёплый подтон) / смешанная / медная (холодный подтон)
    if o2 >= UVB_HIGH:
        iron, hemoc = 1.0, 0.0
    elif o2 >= UVB_LOW:
        hemoc = (UVB_HIGH - o2) / (UVB_HIGH - UVB_LOW)
        iron = 1.0 - hemoc
    else:
        iron, hemoc = 0.0, 1.0

    # 5) Слои кожи: УФ -> утолщение защитных слоёв, гравитация -> дерма/гиподерма
    corneum = 8.0 + 24.0 * mel                                   # мкм
    epidermis = 45.0 + 65.0 * mel                                # мкм
    dermis = 1.4 * (1.0 + 0.35 * (g - 1.0)) + 0.8 * mel          # мм
    hypodermis = max(0.8, 3.2 * (1.0 - 0.25 * (g - 1.0)))        # мм

    # 6) Текстура: разброс минералов -> камуфляжная мозаика, аридность -> чешуя
    dispersion = float(np.sqrt(np.var(list(env.mineral_fractions.values())))
                       * max(len(env.mineral_fractions), 1))
    mottle_scale = 1.5 + 9.0 * dispersion                        # см
    mottle_contrast = float(np.clip(0.25 + 0.7 * dispersion + 0.2 * (1.0 - env.mean_albedo),
                                    0.05, 1.0))
    aridity = 1.0 - env.mineral_fractions.get("carbonate", 0.0) \
                 - env.mineral_fractions.get("salt_crust", 0.0)
    scale_coverage = float(np.clip(0.45 * min(uv, 1.5) / 1.5 * max(aridity, 0.0)
                                   + 0.15 * max(g - 1.0, 0.0), 0.0, 0.85))
    pore_density = float(np.clip(0.85 - 0.35 * max(g - 1.0, 0.0) - 0.2 * mel, 0.15, 1.0))
    ridge_order = float(np.clip(0.30 + 0.50 * max(g - 1.0, 0.0) + 0.20 * scale_coverage, 0.0, 1.0))
    sheen = float(np.clip(0.15 + 0.30 * pheo + 0.15 * hemoc, 0.0, 0.90))

    # 7) Кривая отражательной способности (видимый диапазон)
    wl = env.wl
    vis = (wl >= 380.0) & (wl <= 750.0)
    w = wl[vis]
    base = 0.52 + 0.06 * np.clip((w - 380.0) / 370.0, 0.0, 1.0)          # база чуть теплее в красном
    a_mel = np.exp(-(w - 300.0) / 280.0)                                  # меланин: спад к красному
    a_pheo = 0.45 * np.exp(-((w - 500.0) / 90.0) ** 2) \
        + 0.30 * np.exp(-((w - 400.0) / 60.0) ** 2)
    a_caro = np.clip(caro / 400.0, 0.0, 1.0) * np.exp(-((w - 478.0) / 42.0) ** 2)
    R = base * (1.0 - 2.2 * mel * a_mel) * (1.0 - 0.50 * pheo * a_pheo) * (1.0 - 0.35 * a_caro)
    R = np.clip(R, 0.02, 0.97)
    R_full = np.zeros_like(wl, dtype=float)
    R_full[vis] = R

    # 8) Колориметрия
    rgb_canonical = spectrum_to_rgb(R_full, wl)                        # нейтральный свет
    rgb_native = spectrum_to_rgb(env.surface_spectrum * R_full, wl)    # родной свет звезды
    iron_rgb = np.array([0.72, 0.30, 0.26])
    copper_rgb = np.array([0.30, 0.62, 0.78])
    undertone = iron_rgb * iron + copper_rgb * hemoc
    sss = mix(rgb_canonical, undertone, 0.55)
    specular = np.clip(mix(rgb_canonical, undertone, 0.35) + 0.10, 0.0, 1.0)
    tint_lo = shade(mix(rgb_canonical, env.dust_rgb, 0.15), 0.70)      # ночь/покой
    tint_hi = shade(mix(rgb_canonical, env.dust_rgb, 0.10), 1.18)      # пик дня

    # 9) Черты вида (для карточки и промпта)
    blood_desc = ("железная (тёплый подтон)" if hemoc < 0.34
                  else "смешанная" if hemoc < 0.67
                  else "медная (холодный подтон)")
    traits = [
        f"меланиновый щит {mel:.2f} — доминирующий защитный пигмент (УФ-фактор {uv:.2f} относительно Земли)",
        f"феомеланин-аналог {pheo:.2f}: тёплые пигменты под {'тёплым' if warmth > 0.4 else 'нейтральным'} светом звезды",
        f"каротиноиды ~{caro:.0f} ppm (диет-прокси: {veg:.0%} «растительной» минералогии грунта)",
        f"кровь {blood_desc} (O2 {o2:.2f}) — подтон в тенях {rgb_to_hex(undertone)}",
        f"роговой слой {corneum:.0f} мкм, эпидермис {epidermis:.0f} мкм, дерма {dermis:.1f} мм (гравитация {g:.2f} g)",
        f"мозаичность ~{mottle_scale:.1f} см, контраст {mottle_contrast:.2f} — камуфляж под грунт {env.dust_hex}",
        f"чешуйчатые поля: {scale_coverage:.0%} покрытия; гребни упорядочены на {ridge_order:.0%}",
        f"суточная миграция пигмента: тон дрейфует от {rgb_to_hex(tint_lo)} (ночь/покой) "
        f"до {rgb_to_hex(tint_hi)} (пик дня) при {day:.0f}-часовых сутках",
    ]
    if env.insolation_factor < 0.85:
        traits.append(f"низкая инсоляция {env.insolation_factor:.2f} — кожа использует "
                      f"отражённый от грунта свет (альбедо {env.mean_albedo:.2f})")

    env_summary = {
        "teff_k": inp.teff_k,
        "radius_solar": inp.radius_solar,
        "distance_au": inp.distance_au,
        "gravity_g": g,
        "day_hours": day,
        "o2_fraction": o2,
        "insolation_factor": round(env.insolation_factor, 3),
        "uv_factor": round(uv, 3),
        "peak_wl_nm": round(env.peak_wl_nm, 1),
        "ambient_light_hex": env.ambient_hex,
        "dust_hex": env.dust_hex,
        "mean_albedo": round(env.mean_albedo, 3),
        "minerals": env.mineral_fractions,
    }

    vis_idx = np.where(vis)[0][::2]
    reflectance = {
        "wl_nm": [round(float(wl[i]), 1) for i in vis_idx],
        "R": [round(float(R_full[i]), 4) for i in vis_idx],
    }

    return SkinSpec(
        species_name=species_name,
        pigments={
            "melanin_analogue": round(mel, 4),
            "pheomelanin_analogue": round(pheo, 4),
            "carotenoid_ppm": round(caro, 1),
            "blood_iron_fraction": round(iron, 4),
            "blood_hemocyanin_fraction": round(hemoc, 4),
        },
        layers={
            "stratum_corneum_um": round(corneum, 1),
            "epidermis_um": round(epidermis, 1),
            "dermis_mm": round(dermis, 3),
            "hypodermis_mm": round(hypodermis, 3),
        },
        texture={
            "pore_density": round(pore_density, 3),
            "mottle_scale_cm": round(mottle_scale, 2),
            "mottle_contrast": round(mottle_contrast, 3),
            "scale_coverage": round(scale_coverage, 3),
            "ridge_order": round(ridge_order, 3),
            "sheen": round(sheen, 3),
        },
        color={
            "canonical_hex": rgb_to_hex(rgb_canonical),
            "native_hex": rgb_to_hex(rgb_native),
            "undertone_hex": rgb_to_hex(undertone),
            "specular_hex": rgb_to_hex(specular),
            "sss_hex": rgb_to_hex(sss),
        },
        adaptive_tint={
            "min_hex": rgb_to_hex(tint_lo),
            "max_hex": rgb_to_hex(tint_hi),
            "cycle_note": f"при {day:.0f}-часовых сутках хроматофорная миграция медленная; "
                          f"полный цикл ~{day * 0.4:.0f} ч",
        },
        traits=traits,
        env_summary=env_summary,
        reflectance=reflectance,
        notes="Модель v0.1: упрощённая физика атмосферы и гауссова колориметрия; "
              "см. docs/METHODOLOGY.md. Коэффициенты биологии — в xenoskin/skin.py.",
    )
