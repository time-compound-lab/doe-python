"""第1章の演習の解答（付録A）

実行：python3 answers/ans01.py
第1章のコード（ch01.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch01.py").read_text(encoding="utf-8"))

rng = np.random.default_rng(0)
hit = sum(any(p_value(0) < 0.05 for _ in range(5))
          for _ in range(1000))
print(hit, "回")


rng = np.random.default_rng(0)
line = 0.05 / 20
hit = sum(any(p_value(0) < line for _ in range(20))
          for _ in range(1000))
print(hit, "回")
