"""xenoskin — процедурный движок кожи для вселенной «СФЕРА ПРЕДЕЛА».

Считает структуру кожи аборигенов (хомоэтериан и других рас) из
астрономических и геологических параметров мира и автоматически
переносит её на фото и видео («фотошоп на стероидах» для ИИ-пайплайнов).
"""
__version__ = "0.1.0"

from .config import EngineOptions, load_config
from .physics import Atmosphere, Environment, EnvironmentInputs, build_environment
from .skin import SkinSpec, build_skin_spec, spec_from_dict, spec_to_dict
from .prompt import build_prompts, species_card_md

__all__ = [
    "EngineOptions", "load_config",
    "Atmosphere", "Environment", "EnvironmentInputs", "build_environment",
    "SkinSpec", "build_skin_spec", "spec_to_dict", "spec_from_dict",
    "build_prompts", "species_card_md",
]
