"""実験計画の道具箱。第2章から第9章までに作る関数をまとめたもの"""
from itertools import combinations

import numpy as np
from scipy import stats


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


def hidden(cols, col):
    """col 列に出る、2 つの要因の交互作用を全部"""
    return [f"{p}:{q}"
            for p, q in combinations(cols, 2)
            if cols[p] ^ cols[q] == col]


def report(y, cols, *pairs, table=L8):
    """分散分析表に、同じ列にいる疑う相手を付ける"""
    y = np.asarray(y, float)
    r = y.size // len(table)       # くり返しの数
    d = {k: np.repeat(table[:, c - 1], r)
         for k, c in cols.items()}
    t = anova(y.ravel(), d, *cols, *pairs, show=False)
    head = "S   f      F0       p  same col"
    print(" " * 11 + head)
    empty = set(range(1, table.shape[1] + 1))
    for name in [*cols, *pairs]:
        S, f, V, F0, p = t[name]
        col = 0
        for k in name.split(":"):
            col ^= cols[k]
        empty.discard(col)
        h = [x for x in hidden(cols, col)
             if x != name]
        print(f"{name:3}{S:9.2f}{f:4}"
              f"{F0:8.2f}{p:8.4f}  ",
              " ".join(h) or "-", sep="")
    S, f, _ = t["e"]
    h = [x for c in sorted(empty)
         for x in hidden(cols, c)]
    print(f"e  {S:9.2f}{f:4}", " " * 18,
          " ".join(h) or "-", sep="")
    return t


def assign(names, *pairs, table=L8):
    """割り付けを探す。pairs は調べたい交互作用 "A:B"

    （隠れる交互作用の数, 要因 → 列番号）を返す
    """
    want = [p.split(":") for p in pairs]
    best = [10 ** 9, None]

    def go(cols):
        known = [cols[p] ^ cols[q] for p, q in want
                 if p in cols and q in cols]
        keep = [*cols.values(), *known]
        if len(set(keep)) < len(keep):
            return                      # 列が重なった
        bad = sum(len(hidden(cols, c)) for c in keep)
        bad -= len(known)
        if bad >= best[0]:
            return                      # もう勝てない
        if len(cols) == len(names):
            best[:] = bad, cols
            return
        k = len(cols)
        free = range(1, table.shape[1] + 1)
        for c in [k + 1] if k < 2 else free:
            go({**cols, names[k]: c})

    go({})
    return tuple(best)


L9 = np.array([[a, b, (a + b) % 3, (a + 2 * b) % 3]
               for a in range(3) for b in range(3)])

L18 = np.array([[int(c) for c in row] for row in """
00000000 00111111 00222222
01001122 01112200 01220011
02010212 02121020 02202101
10022110 10100221 10211002
11012021 11120102 11201210
12021201 12102012 12210120
""".split()])
