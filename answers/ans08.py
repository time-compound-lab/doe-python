"""第8章の演習の解答（付録A）

実行：python3 answers/ans08.py
第8章のコード（ch08.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch08.py").read_text(encoding="utf-8"))

bad, c = assign("ABCDEFG", "A:B", "A:C", table=L16)
print("隠れる数", bad, "列", list(c.values()))


print([hidden(c, j) for j in c.values()])
print(hidden(c, c["A"] ^ c["B"]))
print(hidden(c, c["A"] ^ c["C"]))
