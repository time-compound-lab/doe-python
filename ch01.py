"""第1章 効かない条件を20個試すと、1個は「効く」

実行：python3 ch01.py
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(6)


def peel(n, effect=0):
    """はがれ強さを n 回測る。effect は添加剤の効き目"""
    return rng.normal(37 + effect, 1.5, n).round(1)


without = peel(5)
water = peel(5)
print("入れない　", without)
print("水を入れた", water)
m1, m2 = without.mean(), water.mean()
print(f"平均 {m1:.2f} と {m2:.2f}")


from itertools import combinations


def shuffle_p(a, b):
    """2 組の差以上の差が出る分け方の割合"""
    both = np.concatenate([a, b])
    gap = abs(b.mean() - a.mean())
    hit = total = 0
    n = range(len(both))
    for pick in combinations(n, len(a)):
        rest = np.delete(both, pick)
        g = abs(rest.mean() - both[list(pick)].mean())
        hit += g >= gap - 1e-9
        total += 1
    return hit, total


hit, total = shuffle_p(without, water)
print(f"{total} 通りのうち {hit} 通り = {hit/total:.2f}")


p = stats.ttest_ind(without, water).pvalue
print(f"t 検定の p = {p:.2f}")


def p_value(effect):
    a, b = peel(5), peel(5, effect)
    return stats.ttest_ind(a, b).pvalue


rng = np.random.default_rng(0)
ps = np.array([p_value(0) for _ in range(1000)])
print("有意（p < 0.05）", (ps < 0.05).sum(), "回")
count = np.histogram(ps, 10, (0, 1))[0]
print("0.1 刻みの回数")
print(count.reshape(2, 5))


rng = np.random.default_rng(0)
ps3 = np.array([p_value(3) for _ in range(1000)])
print("有意", (ps3 < 0.05).sum(), "回")
count = np.histogram(ps3, 10, (0, 1))[0]
print(count.reshape(2, 5))


rng = np.random.default_rng(0)
hits = np.array([
    sum(p_value(0) < 0.05 for _ in range(20))
    for _ in range(1000)])
print("1 つ以上が有意", (hits > 0).sum(), "回")
print("有意になった数の平均", hits.mean())
print("計算では", round(1 - 0.95 ** 20, 3))


rng = np.random.default_rng(0)
again = checked = 0
for _ in range(1000):
    if any(p_value(0) < 0.05 for _ in range(20)):
        checked += 1
        again += p_value(0) < 0.05
print(checked, "回のうち、2 度目も有意は", again, "回")


rng = np.random.default_rng(1)
for n in (5, 100, 10000):
    a, b = peel(n), peel(n, 0.1)
    p = stats.ttest_ind(a, b).pvalue
    print(f"{n:6} 個ずつ  差 {b.mean() - a.mean():5.2f}"
          f"  p = {p:.4f}")


rng = np.random.default_rng(3)
a, b = peel(5), peel(5, 3)
r = stats.ttest_ind(b, a).confidence_interval()
print(f"差 {b.mean() - a.mean():.2f}"
      f"  95% 信頼区間 {r.low:.2f} 〜 {r.high:.2f}")
