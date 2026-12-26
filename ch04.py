"""第4章 一つずつ変える実験は、頂上を見落とす

実行：python3 ch04.py
"""
import numpy as np
from scipy import stats
from doe import anova

# 本当の平均。行が温度（0 低・1 高）、列が時間（0 短・1 長）
TRUE = np.array([[30, 38],
                 [40, 36]])

now = (0, 1)
print("いまの条件", TRUE[now])
print("温度だけ上げる", TRUE[1, 1])
print("時間だけ短くする", TRUE[0, 0])
print("両方を変える", TRUE[1, 0])


def ridge(t, m):
    """温度 t℃・時間 m 分の本当の強さ（斜めの尾根）"""
    u, v = (t - 140) / 20, (m - 30) / 10
    side, along = u + v, u - v - 4
    return 40 - 2 * side ** 2 - 0.5 * along ** 2


T, M = range(100, 181, 20), range(10, 51, 10)
t, m = 120, 30
print(f"始め {t}℃ {m}分  {ridge(t, m):.1f}")
for _ in range(3):
    t = max(T, key=lambda x: ridge(x, m))
    m = max(M, key=lambda x: ridge(t, x))
    print(f"    {t}℃ {m}分  {ridge(t, m):.1f}")
top = max(((ridge(a, b), a, b) for a in T for b in M))
print(f"頂上 {top[1]}℃ {top[2]}分  {top[0]:.1f}")


rng = np.random.default_rng(5)
A = np.repeat([0, 0, 1, 1], 2)
B = np.repeat([0, 1, 0, 1], 2)
y = (TRUE[A, B] + rng.normal(0, 1, 8)).round(1)
print(y.reshape(4, 2))
table = anova(y, {"A": A, "B": B}, "A", "B", "A:B")


mean = y.reshape(4, 2).mean(axis=1).reshape(2, 2)
print(mean)
a = mean[1].mean() - mean[0].mean()
b = mean[:, 1].mean() - mean[:, 0].mean()
ab = (mean[0, 1] + mean[1, 0]
      - mean[0, 0] - mean[1, 1]) / 2
for name, gap in (("温度", a), ("時間", b), ("組", ab)):
    S = 8 * gap ** 2 / 4
    print(f"{name}の差 {gap:.2f}  平方和 {S:.2f}")


CROSS = np.array([[30, 38],
                  [38, 30]])
rng = np.random.default_rng(1)
y2 = (CROSS[A, B] + rng.normal(0, 1, 8)).round(1)
t = anova(y2, {"A": A, "B": B}, "A", "B", "A:B")


def by_one(rng):
    """一つずつ変えて、良くなったほうを採る"""
    def m(a, b, n):
        return rng.normal(TRUE[a, b], 1, n).mean()

    base = m(0, 1, 4)
    return (int(m(1, 1, 2) > base),
            int(m(0, 0, 2) <= base))


def factorial(rng):
    """4 通りを 2 回ずつ試し、平均の高い組を採る"""
    g = rng.normal(TRUE, 1, (2, 2, 2)).mean(axis=0)
    return divmod(int(g.argmax()), 2)


for plan in (by_one, factorial):
    rng = np.random.default_rng(0)
    ok = sum(plan(rng) == (1, 0) for _ in range(1000))
    print(f"{plan.__name__:10} {ok}")


rng = np.random.default_rng(2)
A3, B4 = np.repeat(range(3), 4), np.tile(range(4), 3)
effect = (np.array([0, 3, 4])[A3]
          + np.array([0, 1, 3, 2])[B4])
y3 = (30 + effect + rng.normal(0, 1, 12)).round(1)
t = anova(y3, {"A": A3, "B": B4}, "A", "B")


t = anova(y3, {"A": A3, "B": B4}, "A", "B", "A:B")


keep = np.arange(8) != 7            # 最後の 1 個が欠けた
d = {"A": A[keep], "B": B[keep]}
for order in (("A", "B"), ("B", "A")):
    r = anova(y[keep], d, *order, "A:B", show=False)
    print(*order, "の順", end="  ")
    for k in ("A", "B", "A:B"):
        print(f"{k} {r[k][0]:.2f}", end="  ")
    print()
