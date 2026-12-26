"""第2章の演習の解答（付録A）

実行：python3 answers/ans02.py
第2章のコード（ch02.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch02.py").read_text(encoding="utf-8"))

y1 = [32, 34, 33, 33, 35, 38, 38, 37, 37, 36, 38, 37]
r = anova(y1, d, "A")


big = np.array(ohm) * 100
r1 = anova(big, machine, "A")
low = np.array(ohm) - 196
r2 = anova(low, machine, "A", show=False)
print("196 を引いた F0", round(r2["A"][3], 4))


rng = np.random.default_rng(5)
u, w = rng.normal(0, 1, 5), rng.normal(1, 1, 5)
r = anova([*u, *w], {"A": [0] * 5 + [1] * 5}, "A",
          show=False)["A"]
t = stats.ttest_ind(u, w)
t2 = t.statistic ** 2
print(f"t の 2 乗 {t2:.4f}  F0 {r[3]:.4f}")
print(f"p {t.pvalue:.4f}  {r[4]:.4f}")


rng = np.random.default_rng(0)
ps = []
for _ in range(10000):
    three = rng.normal(size=(3, 2))
    p = stats.f_oneway(*three).pvalue
    ps.append(p)
print(f"{np.mean(np.array(ps) < 0.05):.1%}")
