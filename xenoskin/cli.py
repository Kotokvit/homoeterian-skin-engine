"""cli.py — командный интерфейс xenoskin.

Команды: compute, retouch-photo, retouch-video, demo.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .config import load_config
from .physics import build_environment
from .skin import build_skin_spec, spec_to_dict
from .prompt import build_prompts, species_card_md


def _resolve_spec(args) -> dict:
    """--spec (json из compute) либо --config (пересчитать на лету)."""
    spec_path = getattr(args, "spec", None)
    cfg_path = getattr(args, "config", None)
    if spec_path:
        with open(spec_path, "r", encoding="utf-8") as f:
            return json.load(f)
    if cfg_path:
        species, inp, opts = load_config(cfg_path)
        env = build_environment(inp)
        return spec_to_dict(build_skin_spec(env, species_name=species, seed=opts.seed))
    raise SystemExit("укажи --spec (skin_spec.json) или --config (yaml мира)")


def _save_palette_swatch(d: dict, out_png: str) -> None:
    """PNG со свотчами палитры (подписи по-русски через PIL/DejaVu)."""
    from PIL import Image, ImageDraw, ImageFont

    cols = [
        ("Канон (нейтральный свет)", d["color"]["canonical_hex"]),
        ("Вид под родной звездой", d["color"]["native_hex"]),
        ("Подтон (кровь)", d["color"]["undertone_hex"]),
        ("Блик", d["color"]["specular_hex"]),
        ("Подповерхностное рассеяние", d["color"]["sss_hex"]),
        ("Суточный минимум тона", d["adaptive_tint"]["min_hex"]),
        ("Суточный максимум тона", d["adaptive_tint"]["max_hex"]),
    ]
    w_, h_ = 980, 40 + 78 * len(cols)
    img = Image.new("RGB", (w_, h_), (24, 24, 28))
    dr = ImageDraw.Draw(img)
    font = None
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            font = ImageFont.truetype(p, 22)
            break
    if font is None:
        font = ImageFont.load_default()
    y = 16
    for label, hx in cols:
        dr.rectangle([20, y, 150, y + 58], fill=hx)
        dr.text((170, y + 16), f"{label} — {hx}", fill=(230, 230, 235), font=font)
        y += 78
    img.save(out_png)


def cmd_compute(args) -> None:
    species, inp, opts = load_config(args.config)
    env = build_environment(inp)
    spec = build_skin_spec(env, species_name=species, seed=opts.seed)
    d = spec_to_dict(spec)
    os.makedirs(args.out, exist_ok=True)

    with open(os.path.join(args.out, "skin_spec.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    pos, neg = build_prompts(d)
    with open(os.path.join(args.out, "ai_prompt.txt"), "w", encoding="utf-8") as f:
        f.write(pos + "\n\n--- NEGATIVE PROMPT ---\n" + neg + "\n")
    with open(os.path.join(args.out, "negative_prompt.txt"), "w", encoding="utf-8") as f:
        f.write(neg + "\n")
    with open(os.path.join(args.out, "species_card.md"), "w", encoding="utf-8") as f:
        f.write(species_card_md(d) + "\n")
    _save_palette_swatch(d, os.path.join(args.out, "palette.png"))

    print(f"[xenoskin] вид: {species}")
    print(f"  инсоляция {env.insolation_factor:.2f}x Земли, УФ {env.uv_factor:.2f}x, "
          f"свет {env.ambient_hex}, грунт {env.dust_hex}")
    print(f"  канон-тон кожи: {d['color']['canonical_hex']} "
          f"(под родной звездой {d['color']['native_hex']})")
    for fn in ("skin_spec.json", "ai_prompt.txt", "negative_prompt.txt",
               "species_card.md", "palette.png"):
        print(f"  -> {os.path.join(args.out, fn)}")


def cmd_retouch_photo(args) -> None:
    import cv2
    from .retouch import retouch_photo
    d = _resolve_spec(args)
    img = cv2.imread(args.input, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"не удалось прочитать {args.input}")
    out_bgr, mask = retouch_photo(img, d, strength=args.strength,
                                  keep_l=args.keep_luminance,
                                  texture_strength=args.texture_strength,
                                  sheen_strength=args.sheen_strength,
                                  seed=args.seed)
    cv2.imwrite(args.out, out_bgr)
    if args.debug_mask:
        cv2.imwrite(args.debug_mask, (mask * 255).astype(np.uint8))
    print(f"[xenoskin] готово: {args.out} "
          f"(маска кожи покрывает ~{mask.mean():.0%} кадра)")


def cmd_retouch_video(args) -> None:
    from .video import retouch_video
    d = _resolve_spec(args)
    info = retouch_video(args.input, args.out, d, strength=args.strength,
                         keep_audio=args.keep_audio,
                         texture_strength=args.texture_strength,
                         sheen_strength=args.sheen_strength,
                         seed=args.seed)
    print(f"[xenoskin] готово: {args.out} | кадров: {info['frames']} | "
          f"аудиодорожек на выходе: {info['audio_streams_out']} (норма: ровно одна или ноль)")


def run_demo(out_dir: str = "out/demo") -> dict:
    """Сквозной демо-прогон без внешних файлов: конфиг -> spec -> фото -> видео."""
    import cv2
    from .retouch import retouch_photo
    from .video import retouch_video
    from .synth import synth_photo, synth_video_with_audio

    os.makedirs(out_dir, exist_ok=True)
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    cfg = os.path.join(root, "configs", "homoeterian.yaml")
    species, inp, opts = load_config(cfg)
    env = build_environment(inp)
    spec = build_skin_spec(env, species_name=species, seed=opts.seed)
    d = spec_to_dict(spec)
    with open(os.path.join(out_dir, "skin_spec.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)

    img01 = synth_photo(960, 640, seed=21)
    img_bgr = (np.ascontiguousarray(img01[..., ::-1]) * 255).astype(np.uint8)
    out_bgr, _ = retouch_photo(img_bgr, d, keep_l=opts.keep_luminance,
                               texture_strength=opts.texture_strength,
                               sheen_strength=opts.sheen_strength, seed=opts.seed)
    cv2.imwrite(os.path.join(out_dir, "demo_photo_before.png"), img_bgr)
    cv2.imwrite(os.path.join(out_dir, "demo_photo_after.png"), out_bgr)

    vin = os.path.join(out_dir, "demo_video_in.mp4")
    vout = os.path.join(out_dir, "demo_video_after.mp4")
    synth_video_with_audio(vin, frames=48, w=480, h=360, fps=12.0, seed=9)
    info = retouch_video(vin, vout, d, keep_audio=True, seed=opts.seed)

    pos, neg = build_prompts(d)
    with open(os.path.join(out_dir, "ai_prompt.txt"), "w", encoding="utf-8") as f:
        f.write(pos + "\n\n--- NEGATIVE PROMPT ---\n" + neg + "\n")
    print(json.dumps({"out_dir": out_dir, "video": info, "palette": d["color"]},
                     ensure_ascii=False, indent=2))
    return info


def cmd_demo(args) -> None:
    run_demo(args.out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        prog="xenoskin",
        description="Xenobiology skin engine (Sfera Predela canon): параметры мира -> "
                    "структура кожи -> авто-ретушь фото и видео")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("compute", help="рассчитать кожу вида из конфига мира")
    p.add_argument("--config", required=True, help="YAML-конфиг (например configs/homoeterian.yaml)")
    p.add_argument("--out", default="out")
    p.set_defaults(fn=cmd_compute)

    p = sub.add_parser("retouch-photo", help="перенести канон-кожу на фото")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--spec", help="skin_spec.json от compute")
    p.add_argument("--config", help="либо YAML-конфиг мира (пересчёт на лету)")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--keep-luminance", type=float, default=0.85)
    p.add_argument("--texture-strength", type=float, default=0.8)
    p.add_argument("--sheen-strength", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=1408)
    p.add_argument("--debug-mask", help="сохранить маску кожи в PNG")
    p.set_defaults(fn=cmd_retouch_photo)

    p = sub.add_parser("retouch-video", help="перенести канон-кожу на видео (libx264 + звук)")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--spec")
    p.add_argument("--config")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--texture-strength", type=float, default=0.8)
    p.add_argument("--sheen-strength", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=1408)
    p.add_argument("--keep-audio", action=argparse.BooleanOptionalAction, default=True,
                   help="копировать аудиодорожку из источника (по умолчанию да)")
    p.set_defaults(fn=cmd_retouch_video)

    p = sub.add_parser("demo", help="сквозное демо на синтетических материалах")
    p.add_argument("--out", default="out/demo")
    p.set_defaults(fn=cmd_demo)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
