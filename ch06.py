"""第6章 直交表は、「同じ・違う」でできている

実行：python3 ch06.py
"""
import numpy as np
from itertools import combinations
from scipy import stats

a = np.array([0, 0, 0, 0, 1, 1, 1, 1])
b = np.array([0, 0, 1, 1, 0, 0, 1, 1])
c = np.array([0, 1, 0, 1, 0, 1, 0, 1])
print("a と b が違う  ", a ^ b)
print("a と c が違う  ", a ^ c)
print("b と c が違う  ", b ^ c)
print("1 が奇数個     ", a ^ b ^ c)


# doe.py にもあります
def two_level(k):
    """2 水準の直交表。2^k 回、2^k - 1 列"""
    n = 2 ** k
    base = [(np.arange(n) >> (k - 1 - i)) & 1
            for i in range(k)]
    table = []
    for j in range(1, n):
        col = np.zeros(n, int)
        for i in range(k):
            if j >> i & 1:
                col = col ^ base[i]
        table.append(col)
    return np.array(table).T


L4, L8, L16 = two_level(2), two_level(3), two_level(4)
print(L8)
print("L16 は", *L16.shape)


def balanced(table):
    """どの 2 列でも、水準の組が同じ回数ずつ出るか"""
    for a, b in combinations(table.T, 2):
        count = np.bincount(2 * a + b, minlength=4)
        if len(set(count)) > 1:
            return False
    return True


print(balanced(L4), balanced(L8), balanced(L16))


rng = np.random.default_rng(0)
y = rng.normal(0, 1, (10000, 8))
# 1 回と 1 回の差
one = y[:, 1] - y[:, 0]
col = L8[:, 0] == 1
eight = y[:, col].mean(1) - y[:, ~col].mean(1)
print(f"{one.std():.2f}  一つずつ")
print(f"{eight.std():.2f}  直交表")


from doe import anova

EFFECT = {"A": 4, "B": 0, "C": 2, "D": 3, "E": 0}
cols = {"A": 1, "B": 2, "C": 4, "D": 7, "E": 6}
d = {k: L8[:, c - 1] for k, c in cols.items()}
rng = np.random.default_rng(27)
y = 32 + sum(EFFECT[k] * d[k] for k in d)
y = (y + rng.normal(0, 1, 8)).round(1)
print(y.reshape(2, 4))
t = anova(y, d, *"ABCDE")


S = {}
for j in range(1, 8):
    on = L8[:, j - 1] == 1
    S[j] = (y[on].sum() - y[~on].sum()) ** 2 / 8
name = {c: k for k, c in cols.items()}
for j, v in S.items():
    print(f"{j} 列目 {name.get(j, '空き')}  {v:.2f}")
print(f"合計 {sum(S.values()):.2f}")


for fe in (1, 2, 3, 5, 10, 20):
    print(f"誤差の自由度 {fe:2}"
          f"  5% の線 {stats.f.ppf(0.95, 1, fe):6.1f}")


t = anova(y, d, "A", "C", "D")


def pooled(y, keep, rng):
    """大きい keep 個を残した表で、1 つでも有意か

    （混ぜた誤差で比べたとき, 別に測った誤差のとき）
    """
    S = sorted((y[L8[:, j] == 1].sum()
                - y[L8[:, j] == 0].sum()) ** 2 / 8
               for j in range(7))
    fe = 7 - keep
    other = (rng.normal(0, 1, fe) ** 2).sum()
    F0 = np.array([S[-1] / (sum(S[:fe]) / fe),
                   S[-1] / (other / fe)])
    return stats.f.sf(F0, 1, fe) < 0.05


rng = np.random.default_rng(0)
Y = rng.normal(0, 1, (2000, 8))
print("残す数  混ぜた誤差  別の誤差")
for keep in (1, 2, 3):
    r = np.mean([pooled(y, keep, rng) for y in Y], 0)
    print(f"上位 {keep} つ{r[0]:9.0%}{r[1]:11.0%}")
