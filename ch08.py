"""第8章 割り付けを、機械に探させる

実行：python3 ch08.py
"""
import numpy as np
from doe import L8, L16, anova, hidden


# doe.py にもあります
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


print(assign("ABCD", "A:B"))


print(assign("ABCD", "A:B", "C:D"))
print(assign("ABCD", "A:B", "A:C"))
bad, cols = assign("ABCDE", "A:B")
print("隠れる数", bad, "列", *cols.values())


bad, cols = assign("ABCDEF", "A:B", "C:D", table=L16)
print("隠れる数", bad, "列", *cols.values())


from itertools import combinations

every = [f"{p}:{q}"
         for p, q in combinations("ABCDE", 2)]
bad, five = assign("ABCDE", *every, table=L16)
print("隠れる数", bad, "列", *five.values())
used = [*five.values(),
        *(five[p[0]] ^ five[p[2]] for p in every)]
print(*sorted(used))


for table, most in ((L8, 5), (L16, 9)):
    print(f"L{len(table)}")
    for k in range(3, most + 1):
        names = "ABCDEFGHI"[:k]
        pairs = [f"{p}:{q}"
                 for p, q in combinations(names, 2)]
        clear, _ = assign(names, table=table)
        full = assign(names, *pairs, table=table)[1]
        print(f"{k} 要因 隠れる数 {clear:2}"
              " 交互作用も全部", "○" if full else "×")


RUNS = """
00000 28.00  11110 126.50
10111 126.50  01111 45.00
10001 35.00  11000 28.25
10010 85.00  01001 8.00
11011 36.50  00011 33.00
11101 28.50  00101 33.50
01100 36.00  10100 84.00
01010 45.00  00110 106.00
""".split()
got = dict(zip(RUNS[::2], map(float, RUNS[1::2])))

rows = L16[:, [c - 1 for c in five.values()]]
inch = np.array([got["".join(map(str, r))]
                 for r in rows])
S = anova(np.log(inch), dict(zip("ABCDE", rows.T)),
          *"ABCDE", *every, show=False)
for k in sorted(every + list("ABCDE"),
                key=lambda k: -S[k][0])[:8]:
    print(f"{k:4}{S[k][0]:.3f}")


TRUE = np.array([[30, 38], [40, 36]])


def peel(rows, rng):
    A, B, C, D = rows.T
    y = TRUE[A, B] + 3 * D
    return y + rng.normal(0, 1, len(rows))


def gap(on, y):
    return y[on == 1].mean() - y[on == 0].mean()


rng = np.random.default_rng(11)
first = L8[:, :4]
second = 1 - first                      # 裏返し
y1, y2 = peel(first, rng), peel(second, rng)


print("    1回目  2回目    平均  差の半分")
for k, name in enumerate("ABCD"):
    g1 = gap(first[:, k], y1)
    g2 = gap(second[:, k], y2)
    mid, half = (g1 + g2) / 2, (g1 - g2) / 2
    print(f"{name}{g1:7.1f}"
          f"{g2:7.1f}{mid:7.1f}"
          f"{half:9.1f}")


both = np.vstack([first, second])
d = dict(zip("ABCD", both.T))
d["R"] = np.repeat([0, 1], 8)
t = anova(np.concatenate([y1, y2]), d,
          "R", *"ABCD", "A:B", "A:D", "B:D")


# doe.py にもあります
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


sheet({"温度": 1, "時間": 2, "圧力": 4, "下地": 7},
      {"温度": ("120℃", "140℃"),
       "時間": ("10分", "20分"),
       "圧力": ("0.2", "0.4"),
       "下地": ("なし", "あり")},
      seed=1)
