"""第2章 分散分析表を、手と Python で作る

実行：python3 ch02.py
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(0)
for k in (3, 5, 7):
    hit = 0
    for _ in range(2000):
        g = rng.normal(0, 1, (k, 4))    # 全部同じ工程
        hit += any(
            stats.ttest_ind(g[i], g[j]).pvalue < 0.05
            for i in range(k) for j in range(i))
    print(f"{k} 水準  {hit / 20:.1f}%")


p = stats.f.sf(14.4, 2, 9)
print(f"p = {p:.4f}")


# doe.py にもあります
def cells(d, term):
    """水準の組ごとに 1 列（その組なら 1、ほかは 0）"""
    n = len(next(iter(d.values())))
    Z = np.ones((n, 1))
    for name in term.split(":"):
        v = np.asarray(d[name])
        one = v[:, None] == np.unique(v)
        Z = Z[:, :, None] * one[:, None]
        Z = Z.reshape(n, -1)
    return Z


def anova(y, d, *terms, show=True):
    """分散分析表。d は {"A": 水準の列, ...}"""
    y = np.asarray(y, float)
    dev = y - y.mean()
    X, f0, S0 = np.ones((len(y), 1)), 1, dev @ dev
    T, out = (S0, len(y) - 1), {}
    for t in terms:
        X = np.hstack([X, cells(d, t)])
        b, _, f1, _ = np.linalg.lstsq(X, dev, 1e-9)
        S1 = ((dev - X @ b) ** 2).sum()
        out[t] = S0 - S1, int(f1) - f0
        f0, S0 = int(f1), S1
    fe = len(y) - f0
    Ve = S0 / fe if fe else np.nan
    for t, (S, f) in out.items():
        F0 = S / f / Ve
        p = stats.f.sf(F0, f, fe)
        out[t] = S, f, S / f, F0, p
    out["e"], out["T"] = (S0, fe, Ve), T
    if show:
        form = "9.2f", "4d", "9.2f", "8.2f", "8.4f"
        head = "{:>12}{:>4}{:>9}{:>8}{:>8}"
        print(head.format("S", "f", "V", "F0", "p"))
        for t, r in out.items():
            print(f"{t:3}" + "".join(
                f"{x:{w}}" for x, w in zip(r, form)))
    return out


y = [32, 34, 33, 33, 35, 38, 38, 37, 35, 34, 36, 35]
d = {"A": np.repeat([120, 140, 160], 4)}
table = anova(y, d, "A")


import pandas as pd
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm

df = pd.DataFrame({"y": y, **d})
check = anova_lm(ols("y ~ C(A)", df).fit())
print(check.round(4).to_string())


# 196 をこえた分（1 万分の 1 が単位）。1 行が 1 台
over = """
 3052  1240  1890  2569  3403
 3042  3825  1669  3257   422
 1303  2005  2889   343  1811
 2795  1748  1494  1485  -115
 2119  1051  1850    52  2090
""".split()
ohm = [196 + int(x) / 10000 for x in over]
machine = {"A": np.repeat(range(5), 5)}
r = anova(ohm, machine, "A")
print(f"F0   {r['A'][3]:.12f}")
print("NIST 1.180462374403")


g = np.array(y).reshape(3, 4)
t = stats.tukey_hsd(*g)
ci = t.confidence_interval()
for i, j in ((1, 0), (2, 0), (1, 2)):
    gap, p = t.statistic[i, j], t.pvalue[i, j]
    low, high = ci.low[i, j], ci.high[i, j]
    print(f"A{i+1} - A{j+1}  差 {gap:.0f}  "
          f"幅 {low:5.2f} 〜{high:5.2f}  p = {p:.3f}")


rng = np.random.default_rng(0)
trial = {
    "前提どおり":
        lambda: rng.normal(size=(3, 4)),
    "ゆがんだ山":
        lambda: rng.exponential(size=(3, 4)),
    "1 水準だけ 3 倍ばらつく":
        lambda: rng.normal(size=(3, 4))
        * [[1], [1], [3]],
    "同じ品を 2 度ずつ測った":
        lambda: rng.normal(size=(3, 2)).repeat(2, 1),
}
for name, make in trial.items():
    ps = [stats.f_oneway(*make()).pvalue
          for _ in range(10000)]
    rate = np.mean(np.array(ps) < 0.05)
    print(f"{rate:6.1%}  {name}")
