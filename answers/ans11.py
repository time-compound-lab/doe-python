"""第11章の演習の解答（付録A）

実行：python3 answers/ans11.py
第11章のコード（ch11.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch11.py").read_text(encoding="utf-8"))

def plus(A, B, C, z):
    z = np.asarray(z)
    mean = 40 + 6 * B
    return mean + 3 * (1, 0.5)[C] * (1, 1.2)[A] * z


print(recommend(plus, sn))


t = anova(Y.ravel(), d, *"ABCDN",
          "A:N", "B:N", "C:N", "D:N")


s = np.log(Y.std(axis=1, ddof=1))
eta = np.array([sn(y) for y in Y])
for k, col in zip("ABCD", L9.T):
    a = [eta[col == i].mean() for i in range(3)]
    b = [s[col == i].mean() for i in range(3)]
    print(k, *(f"{x:5.1f}" for x in a), " |",
          *(f"{x:5.2f}" for x in b))
