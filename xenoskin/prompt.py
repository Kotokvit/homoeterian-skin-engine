"""prompt.py — текстовые артефакты: ИИ-промпт и карточка вида.

ai_prompt.txt пишется на английском сознательно: генеративные модели
изображений обучены преимущественно на английских описаниях.
species_card.md — по-русски, для канон-работы над книгой.
"""
from __future__ import annotations


def build_prompts(d: dict) -> tuple:
    """dict(spec_to_dict) -> (positive_prompt, negative_prompt). Оба на английском."""
    c, t, p = d["color"], d["texture"], d["pigments"]
    e = d["env_summary"]
    mel = float(p["melanin_analogue"])
    if mel < 0.25:
        tone = "light"
    elif mel < 0.45:
        tone = "medium-bronze"
    elif mel < 0.65:
        tone = "bronze"
    else:
        tone = "deep-dark"
    blood = ("copper-based (cool teal undertone)"
             if float(p["blood_hemocyanin_fraction"]) > 0.34
             else "iron-based (warm undertone)")
    scales = ("partial reptilian scale fields"
              if float(t["scale_coverage"]) > 0.30
              else "smooth mammal-like dermis")
    positive = (
        f"close-up skin detail of a Homoeterian aboriginal (canon: \"Sfera Predela\"), "
        f"{tone} complexion {c['canonical_hex']}, looks {c['native_hex']} under the native star light "
        f"(ambient {e['ambient_light_hex']}), {blood} {c['undertone_hex']} visible in shadows, "
        f"dense melanin shield {mel:.2f} evolved under UV factor {e['uv_factor']}, "
        f"fine epidermal ridges and pores (density {t['pore_density']:.2f}), "
        f"large-scale mottling ~{t['mottle_scale_cm']:.1f} cm patches (contrast {t['mottle_contrast']:.2f}) "
        f"matching {e['dust_hex']} terrain dust, {scales} ({float(t['scale_coverage']):.0%} coverage), "
        f"matte finish with subtle sheen {t['sheen']:.2f}, subsurface scattering tinted {c['sss_hex']}, "
        f"no body hair, photorealistic alien skin texture, high detail"
    )
    negative = (
        "pink human skin, rosy cheeks, blush makeup, sunburn, freckles, "
        "glossy plastic skin, waxy doll surface, uniform airbrushed tone, "
        "body hair, wet shine, human makeup, wrong undertone"
    )
    return positive, negative


def species_card_md(d: dict) -> str:
    """dict(spec_to_dict) -> Markdown-карточка вида (по-русски)."""
    c, t, p, L = d["color"], d["texture"], d["pigments"], d["layers"]
    e = d["env_summary"]
    at = d["adaptive_tint"]
    lines = []
    a = lines.append
    a(f"# {d['species_name']} — карточка вида (модель кожи v0.1)")
    a("")
    a("## Мир (входные параметры)")
    a("")
    a(f"- Звезда: T = {e['teff_k']} K, радиус {e['radius_solar']} солнечных, "
      f"орбита {e['distance_au']} а.е.; пик излучения {e['peak_wl_nm']} нм")
    a(f"- Гравитация {e['gravity_g']} g; сутки {e['day_hours']} ч; O2 {e['o2_fraction']:.2f}")
    a(f"- Инсоляция относительно Земли: {e['insolation_factor']}x; "
      f"УФ-фактор: {e['uv_factor']}x")
    a(f"- Родной свет: `{e['ambient_light_hex']}`; грунт: `{e['dust_hex']}` "
      f"(альбедо {e['mean_albedo']})")
    a("")
    a("## Палитра кожи")
    a("")
    a("| Роль | Цвет |")
    a("|---|---|")
    a(f"| Канон (нейтральный свет) | `{c['canonical_hex']}` |")
    a(f"| Вид под родной звездой | `{c['native_hex']}` |")
    a(f"| Подтон (кровь) | `{c['undertone_hex']}` |")
    a(f"| Блик | `{c['specular_hex']}` |")
    a(f"| Подповерхностное рассеяние | `{c['sss_hex']}` |")
    a(f"| Суточный минимум / максимум | `{at['min_hex']}` / `{at['max_hex']}` |")
    a("")
    a("## Пигменты")
    a("")
    a(f"- Меланин-аналог: {p['melanin_analogue']:.2f}; "
      f"феомеланин-аналог: {p['pheomelanin_analogue']:.2f}; "
      f"каротиноиды ~{p['carotenoid_ppm']:.0f} ppm")
    a(f"- Кровь: железная доля {p['blood_iron_fraction']:.2f}, "
      f"медная доля {p['blood_hemocyanin_fraction']:.2f}")
    a("")
    a("## Слои")
    a("")
    a(f"- Роговый слой {L['stratum_corneum_um']:.0f} мкм; "
      f"эпидермис {L['epidermis_um']:.0f} мкм; "
      f"дерма {L['dermis_mm']:.2f} мм; гиподерма {L['hypodermis_mm']:.2f} мм")
    a("")
    a("## Текстура")
    a("")
    a(f"- Поры (плотность {t['pore_density']:.2f}); мозаика ~{t['mottle_scale_cm']:.1f} см "
      f"(контраст {t['mottle_contrast']:.2f}); чешуйчатые поля {t['scale_coverage']:.0%}; "
      f"гребни упорядочены {t['ridge_order']:.0%}; блеск {t['sheen']:.2f}")
    a("")
    a("## Черты (канон-заметки)")
    a("")
    for tr in d["traits"]:
        a(f"- {tr}")
    a("")
    a("> Значения выведены движком из параметров мира. Если канон книги требует")
    a("> иного — правь `configs/homoeterian.yaml` и перезапускай `xenoskin compute`.")
    return "\n".join(lines)
