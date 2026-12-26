"""第6章の演習の解答（付録A）

実行：python3 answers/ans06.py
第6章のコード（ch06.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch06.py").read_text(encoding="utf-8"))

same = (L16[:, 0] ^ L16[:, 5] == L16[:, 6]).all()
print(1 ^ 6, same)


broken = L8.copy()
broken[0, 0] = 1
print(balanced(L8), balanced(broken))


t = anova(y + 6 * (d["A"] != d["B"]), d, *"ABCDE")
