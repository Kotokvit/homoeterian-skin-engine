"""Мини-демо: пересчитать кожу по канон-конфигу и отретушировать
синтетические фото и видео. Результат — в out/demo (рядом с репозиторием)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from xenoskin.cli import run_demo  # noqa: E402

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "demo")
    run_demo(out)
