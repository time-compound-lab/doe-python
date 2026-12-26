"""第3章の演習の解答（付録A）

実行：python3 answers/ans03.py
第3章のコード（ch03.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch03.py").read_text(encoding="utf-8"))

print(need(3 / 2), need(3 / 1.5))


print(need(1, goal=0.9))


for n in (3, 5, 10):
    every, hit, _ = when_significant(n, diff=2)
    print(f"{n:2} 個ずつ  有意だけ {hit:.2f}"
          f"  本当の {hit / 2:.2f} 倍")
