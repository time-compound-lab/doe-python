"""第12章の演習の解答（付録A）

実行：python3 answers/ans12.py
第12章のコード（ch12.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch12.py").read_text(encoding="utf-8"))

u = np.array([-1, -1, 1, 1, -r, r, 0, 0] + [0] * 5)
v = np.array([-1, 1, -1, 1, 0, 0, -r, r] + [0] * 5)


def real(u, v):
    return 140 + 10 * u, 20 + 6 * v


rng = np.random.default_rng(0)
place, inside = [], 0
for _ in range(1000):
    y = np.array([measure(*real(a, c))
                  for a, c in zip(u, v)])
    point, bend = summit(
        np.linalg.lstsq(surface(u, v), y)[0])
    if bend.max() < 0:
        place.append(real(*point))
        inside += np.hypot(*point) <= r
lo, hi = np.percentile(place, (5, 95), axis=0)
print("頂上と出た回数", len(place))
print("うち範囲の中", inside)
print(f"温度 {lo[0]:.0f} 〜 {hi[0]:.0f}℃")
print(f"時間 {lo[1]:.0f} 〜 {hi[1]:.0f}分")


u, v = (P - 42) / 38, (H - 6) / 4
X = surface(u, v)
b, S, *_ = np.linalg.lstsq(X, uneven)
center = uneven[(u == 0) & (v == 0)]
print("まん中の 3 回", center)
print(f"その標準偏差 {center.std(ddof=1):.2f}")
print(f"曲面からの残り {(S[0] / (11 - 6)) ** 0.5:.2f}")
