"""第10章 タグチメソッド：ばらつきに強い条件を探す

実行：python3 ch10.py
"""
import numpy as np
from doe import L9, anova


def coat(A, B, C, D, N, rng):
    """塗膜の厚さ。N は粘度（-1 低い 〜 +1 高い）"""
    mean = 40 * (1, 1.25, 1.5)[A] * (1, 0.9, 0.8)[B]
    shake = (0.12, 0.04, 0.08)[C]
    return mean * (1 + shake * N) + rng.normal(0, 0.6)


rng = np.random.default_rng(0)
for N in (-1, 1):
    y = [coat(0, 0, 0, 0, N, rng) for _ in range(4)]
    print(f"粘度 {N:+}  ", np.round(y, 1))


rng = np.random.default_rng(3)
Y = np.array([[coat(*row, N, rng)
               for N in (-1, -1, 1, 1)]
              for row in L9]).round(1)
print(" A B C D   粘度 低      粘度 高")
for row, y in zip(L9, Y):
    print(row, y)


# doe.py にもあります
def sn_target(y):
    """望目特性の SN 比"""
    ratio = y.mean() ** 2 / y.var(ddof=1)
    return 10 * np.log10(ratio)


def sensitivity(y):
    return 10 * np.log10(y.mean() ** 2)


SN = np.array([sn_target(y) for y in Y])
SE = np.array([sensitivity(y) for y in Y])


def effects(v):
    """要因ごと、水準ごとの平均"""
    for k, col in zip("ABCD", L9.T):
        m = [v[col == i].mean() for i in range(3)]
        print(k, "  ".join(f"{x:5.1f}" for x in m))


print("SN 比（大きいほど揺れにくい）")
effects(SN)
print("感度（大きいほど厚い）")
effects(SE)


base = SE.mean()
part = {k: [SE[col == i].mean() - base
            for i in range(3)]
        for k, col in zip("ABCD", L9.T)}
print("      B0    B1    B2")
for a in range(3):
    row = [10 ** ((base + part["A"][a] + part["B"][b]
                   + part["C"][1]) / 20)
           for b in range(3)]
    print(f"A{a}", " ".join(f"{x:5.1f}" for x in row))


def confirm(cond, rng, n=20):
    y = np.array([coat(*cond, rng.uniform(-1, 1), rng)
                  for _ in range(n)])
    return y.mean(), y.std(ddof=1), y.min(), y.max()


rng = np.random.default_rng(5)
for name, cond in (("いまの条件", (0, 0, 0, 0)),
                   ("厚さだけ直す", (1, 0, 0, 0)),
                   ("二段階で決めた", (1, 0, 1, 0))):
    m, s, lo, hi = confirm(cond, rng)
    print(name)
    print(f"  平均 {m:.1f} 標準偏差 {s:.1f}"
          f"  {lo:.1f} 〜 {hi:.1f}")


def picks_c1(levels, rng):
    v = np.array([sn_target(np.array(
        [coat(*row, N, rng) for N in levels(rng)]))
        for row in L9])
    m = [v[L9[:, 2] == i].mean() for i in range(3)]
    return int(np.argmax(m)) == 1


plans = {
    "両端に固定": lambda r: (-1, -1, 1, 1),
    "日にまかせる": lambda r: r.uniform(-1, 1, 4),
    "同じ日に 4 回": lambda r: [r.uniform(-1, 1)] * 4,
}
for name, levels in plans.items():
    rng = np.random.default_rng(0)
    ok = [picks_c1(levels, rng) for _ in range(1000)]
    print(f"{sum(ok):5}  {name}")


def sn_small(y):
    y = np.asarray(y, float)
    return -10 * np.log10((y ** 2).mean())


def sn_large(y):
    y = np.asarray(y, float)
    return -10 * np.log10((1 / y ** 2).mean())


print(f"望小  {sn_small([2, 3, 2, 3]):.1f}"
      f"  {sn_small([4, 5, 4, 5]):.1f}")
print(f"望大  {sn_large([38, 40, 39, 41]):.1f}"
      f"  {sn_large([30, 50, 32, 46]):.1f}")
