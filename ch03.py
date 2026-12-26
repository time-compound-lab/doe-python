"""第3章 くり返しは、何回必要か

実行：python3 ch03.py
"""
import numpy as np
from scipy import stats


def power(n, diff, k=2, times=10000, seed=0):
    """検出力：差 diff（σ の何倍か）を見つける割合

    k 水準のうち 1 つだけが、diff だけ高い
    """
    rng = np.random.default_rng(seed)
    y = rng.normal(0, 1, (k, n, times))
    y[0] += diff
    return (stats.f_oneway(*y).pvalue < 0.05).mean()


for n in (3, 5, 10, 17, 23):
    print(f"{n:2} 個ずつ  見つける {power(n, 1):.0%}")


def when_significant(n, diff=1, times=10000):
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, (n, times))
    b = rng.normal(diff, 1, (n, times))
    gap = (b - a).mean(axis=0)
    hit = stats.ttest_ind(a, b).pvalue < 0.05
    found = gap[hit]
    back = (found < 0).mean()
    return gap.mean(), found.mean(), back


for n in (3, 5, 10, 17):
    every, hit, reverse = when_significant(n)
    print(f"{n:2} 個 全部 {every:.2f}"
          f" 有意だけ {hit:.2f} 逆 {reverse:.1%}")


# doe.py にもあります
def exact_power(n, diff, k=2):
    """検出力の計算。k 水準のうち 1 つだけが diff 高い"""
    f1, f2 = k - 1, k * (n - 1)
    spread = n * diff ** 2 * (k - 1) / k
    line = stats.f.ppf(0.95, f1, f2)
    return stats.ncf.sf(line, f1, f2, spread)


def need(diff, k=2, goal=0.8):
    """検出力 goal に届く、いちばん少ないくり返し"""
    n = 2
    while exact_power(n, diff, k) < goal:
        n += 1
    return n


print("差/σ   2水準  3水準  5水準")
for diff in (0.5, 1, 1.5, 2, 3):
    ns = [need(diff, k) for k in (2, 3, 5)]
    print(f"{diff:4}" + "".join(f"{n:7}" for n in ns))


for n, diff, k in ((3, 1, 2), (17, 1, 2), (5, 2, 3)):
    print(f"{power(n, diff, k):.3f}"
          f"  {exact_power(n, diff, k):.3f}")


old = np.array([37.2, 35.9, 38.1])
new = np.array([36.4, 34.8, 37.0])
t = stats.ttest_ind(new, old)
ci = t.confidence_interval()
gap = new.mean() - old.mean()
print(f"差 {gap:.2f}  p = {t.pvalue:.2f}")
print(f"95% 信頼区間 {ci.low:.1f} 〜 {ci.high:.1f}")


rng = np.random.default_rng(0)
for n in (3, 5, 8, 12):
    ok = 0
    for _ in range(2000):
        a, b = rng.normal(0, 1.1, (2, n))
        t = stats.ttest_ind(a, b)
        c = t.confidence_interval()
        ok += -2 < c.low and c.high < 2
    print(f"{n:3} 個ずつ  {ok / 2000:.0%}")


def peek(limit, rng):
    """3 個から始め、有意になったら止める"""
    a, b = rng.normal(size=(2, 3)).tolist()
    while True:
        if stats.ttest_ind(a, b).pvalue < 0.05:
            return True
        if len(a) >= limit:
            return False
        a.append(rng.normal())
        b.append(rng.normal())


rng = np.random.default_rng(0)
for limit in (3, 5, 10, 20):
    hit = sum(peek(limit, rng) for _ in range(2000))
    print(f"最大 {limit:2} 個ずつ  {hit / 20:.1f}%")
