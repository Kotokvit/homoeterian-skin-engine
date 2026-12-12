"""Смоук-тесты xenoskin. Запуск: python tests/test_basic.py (или pytest)."""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from xenoskin.config import load_config
from xenoskin.physics import build_environment
from xenoskin.skin import build_skin_spec, spec_to_dict
from xenoskin.prompt import build_prompts
from xenoskin.retouch import retouch_photo, skin_mask, skin_chroma_stats
from xenoskin.video import retouch_video, _ffprobe_audio_streams
from xenoskin.synth import synth_photo, synth_video_with_audio


def test_compute():
    species, inp, opts = load_config(os.path.join(ROOT, "configs", "homoeterian.yaml"))
    env = build_environment(inp)
    assert 0.3 < env.insolation_factor < 1.5, env.insolation_factor
    spec = build_skin_spec(env, species_name=species, seed=opts.seed)
    d = spec_to_dict(spec)
    hexes = [d["color"][k] for k in ("canonical_hex", "native_hex", "undertone_hex",
                                     "specular_hex", "sss_hex")]
    assert all(h.startswith("#") and len(h) == 7 for h in hexes), hexes
    assert 0.0 <= d["pigments"]["melanin_analogue"] <= 1.0
    pos, neg = build_prompts(d)
    assert "Homoeterian" in pos and len(neg) > 20
    return d


def test_photo_remap(d):
    img01 = synth_photo(640, 448, seed=11)
    img_bgr = (np.ascontiguousarray(img01[..., ::-1]) * 255).astype(np.uint8)
    mask0 = skin_mask(img01)
    L0, a0, b0 = skin_chroma_stats(img01, mask0)
    out_bgr, mask = retouch_photo(img_bgr, d, strength=1.0, seed=1408)
    out01 = out_bgr.astype(np.float32)[..., ::-1] / 255.0
    L1, a1, b1 = skin_chroma_stats(out01, mask)
    moved = float(((a1 - a0) ** 2 + (b1 - b0) ** 2) ** 0.5)
    assert moved > 3.0 or abs(L1 - L0) > 0.02, f"кожа не сместилась: moved={moved}, dL={L1-L0}"
    diff_bg = float(np.abs(out01[10:60, 10:300] - img01[10:60, 10:300]).mean())
    assert diff_bg < 0.02, f"фон изменился: {diff_bg}"


def test_video(d, tmp):
    in_path = os.path.join(tmp, "in.mp4")
    out_path = os.path.join(tmp, "out.mp4")
    synth_video_with_audio(in_path, frames=36, w=320, h=240, fps=12.0, seed=5)
    assert _ffprobe_audio_streams(in_path) == 1
    info = retouch_video(in_path, out_path, d, keep_audio=True)
    assert info["frames"] == 36
    assert info["audio_streams_out"] == 1, info  # ровно одна аудиодорожка
    assert os.path.getsize(out_path) > 10000


def main():
    tmp = tempfile.mkdtemp(prefix="xenoskin_test_")
    d = test_compute()
    print("OK  compute")
    test_photo_remap(d)
    print("OK  photo remap")
    test_video(d, tmp)
    print("OK  video remap + audio mux")
    print("ALL TESTS OK")


if __name__ == "__main__":
    main()
