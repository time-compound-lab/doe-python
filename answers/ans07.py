"""第7章の演習の解答（付録A）

実行：python3 answers/ans07.py
第7章のコード（ch07.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch07.py").read_text(encoding="utf-8"))

rng = np.random.default_rng(0)
rows = L8[:, :4]
y = [peel(*r, rng) - 6 * r[2] for r in rows]
t = report(y, {"A": 1, "B": 2, "C": 3, "D": 4})


for name, v in parts(2, (1, 2, 3, 4, 5)):
    print(f"{v:7.2f}  {name}")


free = 0
for cols in permutations(range(1, 8), 5):
    c = dict(zip("ABCDE", cols))
    free += not any(hidden(c, j) for j in cols)
print(free, "通り")
