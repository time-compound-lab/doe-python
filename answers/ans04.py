"""第4章の演習の解答（付録A）

実行：python3 answers/ans04.py
第4章のコード（ch04.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch04.py").read_text(encoding="utf-8"))

TRUE = np.array([[30, 34], [36, 40]])
for plan in (by_one, factorial):
    rng = np.random.default_rng(0)
    ok = sum(plan(rng) == (1, 1) for _ in range(1000))
    print(f"{plan.__name__:10} {ok}")


found = 0
for t0 in T:
    for m0 in M:
        t, m = t0, m0
        for _ in range(9):
            t = max(T, key=lambda x: ridge(x, m))
            m = max(M, key=lambda x: ridge(t, x))
        found += (t, m) == (180, 10)
print(found, "通り")
