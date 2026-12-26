"""第9章の演習の解答（付録A）

実行：python3 answers/ans09.py
第9章のコード（ch09.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch09.py").read_text(encoding="utf-8"))

for j, v in leak(L18, 7, 8).items():
    print(f"  {j} 列目 {v:.3f}")


AB = AB / 2
for j, v in false_alarm(L18, 2, 3, 1).items():
    print(f"  {j} 列目 {v:.0%}")


best = {}
for k, v in d18.items():
    m = [y[v == i].mean() for i in range(v.max() + 1)]
    best[k] = int(np.argmax(m))
guess, _ = predict(y, d18, best, repeat=4)
real = 30 + sum(GAIN[k][best[k]] for k in GAIN)
print("選んだ水準", *best.values())
print(f"予想 {guess:.1f}  本当 {real}")
