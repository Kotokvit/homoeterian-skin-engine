"""retouch.py — авторедактор кожи на фото («фотошоп на стероидах»).

Пайплайн:
  1. маска кожи: диапазон YCrCb + морфология + растушёвка (рассчитана на
     «человеческие» черновики от генеративных моделей; можно подать свою маску);
  2. перенос хромы: в LAB цельные a*/b* вида заменяют медиану кожи исходника,
     L* двигается лишь на долю (сохраняем светотень и объём лица);
  3. подтон крови в тенях (железный тёплый / медный холодный);
  4. процедурные карты: поры (мелкий шум), мозаика-камуфляж (крупный шум в цвет
     грунта), гребни (ориентированный синус с варпом шумом);
  5. блик-завеска: верхний дециль яркости в маске подкрашивается specular-цветом.
"""
from __future__ import annotations

import numpy as np
import cv2

from .palette import hex_to_rgb


# --------------------------- процедурные поля -------------------------------

def _value_noise(shape, cells_x: int, seed: int, octaves: int = 3) -> np.ndarray:
    """Многооктавный value-noise (сетка случайных значений + бикубическое растяжение)."""
    h, w = shape
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        cx = max(2, int(cells_x * (2 ** o)))
        cy = max(2, int(round(cx * h / w)))
        grid = rng.random((cy, cx)).astype(np.float32)
        img = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += img * amp
        total += amp
        amp *= 0.55
    return acc / max(total, 1e-6)


def _ridged_noise(shape, cells_x: int, angle_deg: float, seed: int, warp: float = 0.35) -> np.ndarray:
    """Ориентированные гребни: синус вдоль направления + варп шумом."""
    h, w = shape
    base = _value_noise(shape, cells_x, seed, 2)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.deg2rad(angle_deg)
    u = (xx * np.cos(a) + yy * np.sin(a)) / max(w, 1) * cells_x
    field = 0.5 + 0.5 * np.sin(2.0 * np.pi * (u + warp * (base - 0.5)))
    return field.astype(np.float32)


def _smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_texture_fields(shape, spec_dict: dict, seed: int = 1408) -> dict:
    """Готовые карты текстуры под форму кадра (считаются один раз на фото;
    для видео — кроссфейд двух наборов, см. video.py)."""
    t = spec_dict["texture"]
    h, w = shape
    pore_cells = max(24, int(w / 14))
    mottle_cells = max(3, int(round(100.0 / max(float(t["mottle_scale_cm"]), 1.0))))
    return {
        "pores": _value_noise(shape, pore_cells, seed + 1, 3),
        "mottle": _value_noise(shape, mottle_cells, seed + 2, 3),
        "ridges": _ridged_noise(shape, 18, 24.0, seed + 3),
    }


# --------------------------- маска и колориметрия ----------------------------

def skin_mask(rgb01: np.ndarray) -> np.ndarray:
    """Маска кожи 0..1 (YCrCb-диапазон человеческой кожи + морфология)."""
    u8 = (np.clip(rgb01, 0.0, 1.0) * 255).astype(np.uint8)
    ycrcb = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    m = ((cr >= 133) & (cr <= 183) & (cb >= 77) & (cb <= 128) & (y > 50)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.GaussianBlur(m.astype(np.float32), (31, 31), 0)
    return np.clip(mask, 0.0, 1.0)


def rgb_to_lab(rgb01: np.ndarray) -> np.ndarray:
    img = np.ascontiguousarray(np.clip(rgb01, 0.0, 1.0).astype(np.float32))
    return cv2.cvtColor(img, cv2.COLOR_RGB2LAB)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    img = np.ascontiguousarray(np.asarray(lab, dtype=np.float32))
    return np.clip(cv2.cvtColor(img, cv2.COLOR_LAB2RGB), 0.0, 1.0)


def target_abL(canonical_rgb) -> tuple:
    """Целевые (L, a, b) канонического цвета вида."""
    lab = rgb_to_lab(np.array([[[canonical_rgb[0], canonical_rgb[1], canonical_rgb[2]]]], np.float32))
    return float(lab[0, 0, 0]), float(lab[0, 0, 1]), float(lab[0, 0, 2])


def skin_chroma_stats(rgb01: np.ndarray, mask: np.ndarray, thresh: float = 0.5) -> tuple:
    """(L, a, b) медианы кожи в маске; если маска пуста — по всему кадру."""
    lab = rgb_to_lab(rgb01)
    sel = mask >= thresh
    if int(sel.sum()) < 50:
        sel = np.ones_like(mask, dtype=bool)
    L = float(np.median(lab[..., 0][sel]))
    a = float(np.median(lab[..., 1][sel]))
    b = float(np.median(lab[..., 2][sel]))
    return L, a, b


# --------------------------- главный перенос ---------------------------------

def apply_remap(rgb01, mask, tgt, cur, spec_dict, strength=1.0, keep_l=0.85,
                texture_strength=0.8, sheen_strength=0.7, fields=None) -> np.ndarray:
    """tgt/cur = (L, a, b). Возвращает rgb01 после переноса кожи."""
    tL, ta, tb = tgt
    cL, ca, cb = cur
    lab = rgb_to_lab(rgb01)
    lab[..., 0] = lab[..., 0] + (tL - cL) * mask * (1.0 - keep_l) * strength
    lab[..., 1] = lab[..., 1] + (ta - ca) * mask * strength
    lab[..., 2] = lab[..., 2] + (tb - cb) * mask * strength
    img = lab_to_rgb(lab)

    L01 = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float32)

    # подтон крови в тенях
    undertone = np.asarray(hex_to_rgb(spec_dict["color"]["undertone_hex"]), dtype=np.float32)
    sh_w = ((1.0 - L01) ** 2) * mask * 0.35 * strength
    img = np.clip(img * (1.0 - sh_w[..., None]) + img * undertone[None, None] * 1.45 * sh_w[..., None], 0.0, 1.0)

    if fields:
        tex = spec_dict["texture"]
        # поры
        pore_map = _smoothstep(fields["pores"], 0.62, 0.85)
        img = img * (1.0 - 0.22 * texture_strength * pore_map[..., None] * mask[..., None])
        # мозаика-камуфляж в цвет грунта
        dust = np.asarray(hex_to_rgb(spec_dict["env_summary"]["dust_hex"]), dtype=np.float32)
        wm = 0.35 * texture_strength * _smoothstep(fields["mottle"], 0.35, 0.75) * mask
        img = img * (1.0 - wm[..., None]) + img * dust[None, None] * 1.25 * wm[..., None]
        # гребни
        wrid = 0.18 * texture_strength * (0.4 + 0.6 * float(tex["ridge_order"])) * fields["ridges"] * mask
        img = np.clip(img * (1.0 - wrid[..., None] * 0.5) + img * 1.12 * wrid[..., None], 0.0, 1.0)

    img = np.clip(img, 0.0, 1.0)

    # блик-завеска (верхний дециль яркости в маске)
    if (mask > 0.5).sum() > 100:
        thr = float(np.quantile(L01[mask > 0.5], 0.8))
    else:
        thr = 0.8
    spec_rgb = np.asarray(hex_to_rgb(spec_dict["color"]["specular_hex"]), dtype=np.float32)
    hi = _smoothstep(L01, thr, 1.0) * mask * sheen_strength * float(spec_dict["texture"]["sheen"])
    img = np.clip(img + (spec_rgb[None, None] - img) * hi[..., None] * 0.5, 0.0, 1.0)
    return img


def retouch_photo(img_bgr: np.ndarray, spec_dict: dict, strength: float = 1.0,
                  keep_l: float = 0.85, texture_strength: float = 0.8,
                  sheen_strength: float = 0.7, seed: int = 1408,
                  mask_override=None):
    """BGR uint8 -> (BGR uint8 после ретуши, маска 0..1)."""
    rgb01 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mask = mask_override if mask_override is not None else skin_mask(rgb01)
    tgt = target_abL(hex_to_rgb(spec_dict["color"]["canonical_hex"]))
    cur = skin_chroma_stats(rgb01, mask)
    fields = make_texture_fields(rgb01.shape[:2], spec_dict, seed)
    out = apply_remap(rgb01, mask, tgt, cur, spec_dict, strength=strength,
                      keep_l=keep_l, texture_strength=texture_strength,
                      sheen_strength=sheen_strength, fields=fields)
    out_u8 = (np.clip(out, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)
    return cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR), mask
