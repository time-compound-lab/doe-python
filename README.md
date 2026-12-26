# 『実験計画法入門　Python で直交表と分散分析』のコード

一元配置からタグチメソッド・応答曲面法まで　少ない実験で効く要因を見つける

Time & Compound Lab の本『実験計画法入門　Python で直交表と分散分析』（ポール・エスクード）に載っているコードの全部です。

## 手に入れ方

- 緑の「Code」ボタン →「Download ZIP」で、まとめて手に入ります。
- git を使うなら：`git clone https://github.com/time-compound-lab/doe-python.git`

## 動かし方

必要なもの：Python 3.12 以上と numpy・scipy（pip install numpy scipy）。第2章の照合だけ、pandas と statsmodels も使います

例：

```
python3 ch07.py
python3 answers/ans07.py
```

## フォルダ

`doe.py` は、本で作る道具（分散分析表 `anova`、割り付けを探す `assign`、疑う相手つきの表 `report`、くり返しの回数 `need`、指示書 `sheet`、曲面の頂上 `summit`・`rim`、直交表 L4・L8・L16・L9・L18 など）をまとめたものです。`ch01.py`〜`ch13.py` は章ごとのコードで、どれも `doe.py` と同じフォルダに置けば、その章だけで動きます。`answers/` は付録A の演習の解答で、その章のコードを表示なしで動かしてから、続きとして動きます。

## 使ってよい範囲

MIT ライセンスです。自由に写し、直し、使ってください。
