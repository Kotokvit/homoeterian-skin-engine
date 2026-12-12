"""config.py — загрузка YAML-конфига мира в структуры движка."""
from __future__ import annotations

from dataclasses import dataclass

import yaml

from .physics import Atmosphere, EnvironmentInputs


@dataclass
class EngineOptions:
    seed: int = 1408
    strength: float = 1.0
    keep_luminance: float = 0.85
    texture_strength: float = 0.8
    sheen_strength: float = 0.7


def load_config(path: str):
    """YAML -> (species_name, EnvironmentInputs, EngineOptions)."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    star = cfg["star"]
    planet = cfg["planet"]
    atm_cfg = planet.get("atmosphere", {})
    geo = cfg["geology"]

    atm = Atmosphere(
        pressure_atm=float(atm_cfg.get("pressure_atm", 1.0)),
        o2_fraction=float(atm_cfg.get("o2_fraction", 0.21)),
        co2_fraction=float(atm_cfg.get("co2_fraction", 0.0004)),
        ozone_factor=float(atm_cfg.get("ozone_factor", 1.0)),
        haze_optical_depth=float(atm_cfg.get("haze_optical_depth", 0.08)),
        airmass=float(atm_cfg.get("airmass", 1.0)),
    )
    inp = EnvironmentInputs(
        teff_k=float(star["teff_k"]),
        radius_solar=float(star.get("radius_solar", 1.0)),
        distance_au=float(star.get("distance_au", 1.0)),
        gravity_g=float(planet.get("gravity_g", 1.0)),
        day_hours=float(planet.get("day_hours", 24.0)),
        atmosphere=atm,
        minerals=dict(geo.get("minerals", {"basalt": 1.0})),
        uv_exposure_modifier=float(geo.get("uv_exposure_modifier", 1.0)),
    )
    rc = cfg.get("retouch", {})
    opts = EngineOptions(
        seed=int(cfg.get("render", {}).get("seed", 1408)),
        strength=float(rc.get("strength", 1.0)),
        keep_luminance=float(rc.get("keep_luminance", 0.85)),
        texture_strength=float(rc.get("texture_strength", 0.8)),
        sheen_strength=float(rc.get("sheen_strength", 0.7)),
    )
    species = str(cfg.get("species", {}).get("name", "Unknown species"))
    return species, inp, opts
