"""第12章 応答曲面法で、頂上を探す

実行：python3 ch12.py
"""
import numpy as np
from scipy import stats

# 小さい数を 1e-05 の形にせず、38 字で折り返して表示する
np.set_printoptions(
    suppress=True, linewidth=38)


def hill(t, m):
    """温度 t℃、時間 m 分の本当の強さ。頂上は 165℃・28分"""
    u, v = (t - 165) / 20, (m - 28) / 8
    return 60 - 3 * u ** 2 - 2 * v ** 2 + 2 * u * v


rng = np.random.default_rng(12)


def measure(t, m):
    return round(hill(t, m) + rng.normal(0, 0.5), 1)


print("いまの条件", hill(130, 18))


u = np.array([-1, -1, 1, 1, 0, 0, 0])
v = np.array([-1, 1, -1, 1, 0, 0, 0])
y = np.array([measure(130 + 5 * a, 18 + 2 * b)
              for a, b in zip(u, v)])
gu, gv = (y @ u) / 4, (y @ v) / 4
print(y)
print(f"5℃ で {gu:+.2f}、2分 で {gv:+.2f}")
gap = y[:4].mean() - y[4:].mean()
print(f"四隅 − まん中 {gap:+.2f}")


for k in range(0, 11, 2):
    t, m = 130 + 5 * k, 18 + 2 * k * gv / gu
    print(f"{t}℃ {m:4.1f}分  {measure(t, m)}")


r = 2 ** 0.5
u = np.array([-1, -1, 1, 1, -r, r, 0, 0] + [0] * 5)
v = np.array([-1, 1, -1, 1, 0, 0, -r, r] + [0] * 5)


def real(u, v):
    return 160 + 10 * u, 20 + 6 * v


# doe.py にもあります
def surface(u, v):
    """2 次式の 6 つの項"""
    return np.column_stack(
        [np.ones_like(u), u, v, u * u, v * v, u * v])


y = np.array([measure(*real(a, c))
              for a, c in zip(u, v)])
b, S, *_ = np.linalg.lstsq(surface(u, v), y)
print(y)
print("係数")
print(b.round(2))
print(f"誤差の標準偏差 {(S[0] / (13 - 6)) ** 0.5:.2f}")


# doe.py にもあります
def summit(b):
    """停留点と、曲がり方（固有値）"""
    B = np.array([[b[3], b[5] / 2], [b[5] / 2, b[4]]])
    point = np.linalg.solve(-2 * B, b[1:3])
    return point, np.linalg.eigvalsh(B)


point, bend = summit(b)
t, m = real(*point)
print("曲がり方", bend.round(2))
print(f"停留点 {t:.0f}℃ {m:.1f}分")
print(f"まん中からの距離 {np.hypot(*point):.2f}")


# doe.py にもあります
def rim(b, r=2 ** 0.5):
    """まん中から距離 r のふちで、予想がいちばん高い点"""
    a = np.linspace(0, 2 * np.pi, 361)
    edge = r * np.column_stack([np.cos(a), np.sin(a)])
    return edge[np.argmax(surface(*edge.T) @ b)]


point = rim(b)
t, m = real(*point)
top = (surface(*point[:, None]) @ b)[0]
print(f"ふちの最大 {t:.0f}℃ {m:.1f}分")
print(f"予想の強さ {top:.1f}")
print(f"そこでの本当の強さ {hill(t, m):.1f}")


rng = np.random.default_rng(0)
place, height = [], []
peak = inside = 0
for _ in range(1000):
    y = np.array([measure(*real(a, c))
                  for a, c in zip(u, v)])
    b = np.linalg.lstsq(surface(u, v), y)[0]
    point, bend = summit(b)
    peak += bend.max() < 0
    if bend.max() < 0 and np.hypot(*point) <= r:
        inside += 1
    else:
        point = rim(b)
    place.append(real(*point))
    height.append(hill(*place[-1]))
lo, hi = np.percentile(place, (5, 95), axis=0)
print("頂上と出た回数", peak)
print("うち範囲の中", inside)
print(f"温度 {lo[0]:.0f} 〜 {hi[0]:.0f}℃")
print(f"時間 {lo[1]:.0f} 〜 {hi[1]:.0f}分")
low = np.percentile(height, 5)
print(f"本当の強さの下から 5% {low:.1f}")


# 圧力, ガス比, むら, 応力
CVD = np.array([
    [80, 6, 4.6, 8.04], [42, 6, 6.2, 7.78],
    [68.87, 3.17, 3.4, 7.58],
    [15.13, 8.83, 6.9, 7.27],
    [4, 6, 7.3, 6.49], [42, 6, 6.4, 7.69],
    [15.13, 3.17, 8.6, 6.66], [42, 2, 6.3, 7.16],
    [68.87, 8.83, 5.1, 8.33], [42, 10, 5.4, 8.19],
    [42, 6, 5.0, 7.90]])
P, H, uneven, stress = CVD.T
u, v = (P - 42) / 38, (H - 6) / 4


X = surface(u, v)
for name, y in (("むら", uneven), ("応力", stress)):
    b, S, *_ = np.linalg.lstsq(X, y)
    # 係数のばらつきから、係数ごとの p を出す
    se = np.sqrt(S[0] / (11 - 6)
                 * np.diag(np.linalg.inv(X.T @ X)))
    p = 2 * stats.t.sf(abs(b / se), 11 - 6)
    point, bend = summit(b)
    where = 42 + 38 * point[0], 6 + 4 * point[1]
    print(f"{name}の係数と p")
    terms = "1 u v uu vv uv".split()
    for k, x, q in zip(terms, b, p):
        print(f"  {k:2}{x:8.3f}{q:7.3f}")
    print("  曲がり方", bend.round(2))
    print(f"  停留点 圧力 {where[0]:.0f}"
          f" ガス比 {where[1]:.1f}")


def rounded(x):
    return np.where(abs(abs(x) - 0.707) < 0.01,
                    0.71 * np.sign(x), x)


X71 = surface(rounded(u), rounded(v))
print(np.linalg.lstsq(X71, uneven)[0].round(5))


b = np.linalg.lstsq(X, uneven)[0]
point = rim(-b, r=1)
low = (surface(*point[:, None]) @ b)[0]
p, h = 42 + 38 * point[0], 6 + 4 * point[1]
print(f"圧力 {p:.0f} ガス比 {h:.1f}  予想 {low:.1f}")


grid = np.linspace(-1, 1, 41)
U, V = [g.ravel() for g in np.meshgrid(grid, grid)]
inside = U ** 2 + V ** 2 <= 1.0001
# はがれを避けて、ガス比は 5 以上
inside &= 6 + 4 * V >= 4.99
Z1, Z2 = [surface(U[inside], V[inside])
          @ np.linalg.lstsq(X, y)[0]
          for y in (uneven, stress)]
for limit in (8.0, 7.5, 7.0):
    ok = np.flatnonzero(Z2 <= limit)
    k = ok[Z1[ok].argmin()]
    p = 42 + 38 * U[inside][k]
    h = 6 + 4 * V[inside][k]
    print(f"応力 {limit} 以下  むら {Z1[k]:.1f}")
    print(f"  圧力 {p:.0f}  ガス比 {h:.1f}")
