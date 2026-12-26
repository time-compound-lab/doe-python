"""実験計画の道具箱。第2章から第12章までに作る関数をまとめたもの"""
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
        form = "8.2f", "3d", "8.2f", "8.2f", "7.4f"
        head = "{:>11}{:>3}{:>8}{:>8}{:>7}"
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
    if table.max() > 1:
        raise ValueError("2 水準の表だけに使えます")
    if y.size % len(table) or np.isnan(y).any():
        raise ValueError("個数が合わないか、空欄がある")
    # r はくり返しの数
    r = y.size // len(table)
    d = {k: np.repeat(table[:, c - 1], r)
         for k, c in cols.items()}
    t = anova(y.ravel(), d, *cols, *pairs, show=False)
    head = "{:>11}{:>3}{:>8}{:>7} 相手"
    print(head.format("S", "f", "F0", "p"))
    empty = set(range(1, table.shape[1] + 1))
    for name in [*cols, *pairs]:
        S, f, V, F0, p = t[name]
        col = 0
        for k in name.split(":"):
            col ^= cols[k]
        empty.discard(col)
        h = [x for x in hidden(cols, col)
             if x != name]
        print(f"{name:3}{S:8.2f}{f:3}"
              f"{F0:8.2f}{p:7.4f}",
              " ".join(h) or "-")
    S, f, _ = t["e"]
    h = [x for c in sorted(empty)
         for x in hidden(cols, c)]
    print(f"e  {S:8.2f}{f:3}")
    for i in range(0, len(h), 6):
        print("e の相手", *h[i:i + 6])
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


def sheet(cols, levels, table=L8, repeat=1, seed=0,
          excel=False):
    """実験の順番と条件の一覧。levels は要因 → 2 つの値"""
    rng = np.random.default_rng(seed)
    order = rng.permutation(
        np.repeat(range(len(table)), repeat))
    rows = [["順", "行", *cols]]
    for i, r in enumerate(order, 1):
        rows.append([str(i), str(r + 1)] + [
            str(levels[k][table[r, c - 1]])
            for k, c in cols.items()])

    def size(s):
        """全角の文字を 2 と数えた長さ"""
        return sum(1 + (ord(x) > 255) for x in s)

    # どの列も、いちばん長い値に幅をそろえる
    wide = [max(map(size, c)) for c in zip(*rows)]
    for row in rows:
        line = [x + " " * (w - size(x))
                for x, w in zip(row, wide)]
        print("\t".join(row) if excel
              else " ".join(line).rstrip())


def axes(X):
    """X の列で作れる動きの、直交した座標軸"""
    U, s, _ = np.linalg.svd(X)
    return U[:, :(s > 1e-9).sum()]


def leak(table, p, q):
    """p 列 × q 列の交互作用が、各列に漏れる割合"""
    d = {str(j): c for j, c in enumerate(table.T, 1)}
    p, q = str(p), str(q)
    main = axes(np.hstack([cells(d, p), cells(d, q)]))
    Z = cells(d, f"{p}:{q}")
    Z = axes(Z - main @ (main.T @ Z))   # 主効果を除く
    out = {}
    for j in d:
        if j not in (p, q):
            C = cells(d, j)
            C = axes(C - C.mean(axis=0))
            both = ((C.T @ Z) ** 2).sum()
            out[j] = both / Z.shape[1]
    return out


def predict(y, d, best, repeat):
    """best の条件の予想と、その幅（repeat 回の平均）"""
    y = np.asarray(y)
    r = anova(y, d, *best, show=False)
    fe, Ve = r["e"][1:]
    guess = y.mean()
    for k, v in best.items():
        guess += y[d[k] == v].mean() - y.mean()
    used = 1 + sum(r[k][1] for k in best)
    width = stats.t.ppf(0.975, fe) * np.sqrt(
        Ve * (used / len(y) + 1 / repeat))
    return guess, width


def sn_target(y):
    """望目特性の SN 比"""
    ratio = y.mean() ** 2 / y.var(ddof=1)
    return 10 * np.log10(ratio)


def sensitivity(y):
    return 10 * np.log10(y.mean() ** 2)


def ln_s(y):
    """ばらつきだけの物差し。小さいほど良いので符号を変える"""
    return -np.log(y.std(ddof=1))


def surface(u, v):
    """2 次式の 6 つの項"""
    return np.column_stack(
        [np.ones_like(u), u, v, u * u, v * v, u * v])


def summit(b):
    """停留点と、曲がり方（固有値）"""
    B = np.array([[b[3], b[5] / 2], [b[5] / 2, b[4]]])
    point = np.linalg.solve(-2 * B, b[1:3])
    return point, np.linalg.eigvalsh(B)


def rim(b, r=2 ** 0.5):
    """まん中から距離 r のふちで、予想がいちばん高い点"""
    a = np.linspace(0, 2 * np.pi, 361)
    edge = r * np.column_stack([np.cos(a), np.sin(a)])
    return edge[np.argmax(surface(*edge.T) @ b)]
