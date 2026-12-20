# 3d-footprint

GPXの移動軌跡から、3Dプリント可能な模型を作成します。多色印刷に
対応しています。

English version: [README.md](./README.md)

# Formats

入力:

- **GPX** — 模型の対象範囲を決める移動軌跡（20 MBまで）

出力:

- **3MF** — 多色・単一ファイル。カラーミックス（beta版）を有効にすると、手持ちの
  フィラメント（2〜8色）を層ごとに交互に重ねる混色の割り当てを含めます
  （PrusaSlicer 2.9.6以降のColorMix用。「プロジェクトとして開く」で読み込み）
- **STL** — 単色・単一ファイル
- **STL の ZIP** — 色ごとに分割。多色印刷向け
- **GLB** — ブラウザ上のプレビュー用（APIから取得）

# How to Install

```bash
git clone https://github.com/FullteaR/3d-footprint.git
cd 3d-footprint
docker compose up --build
# http://localhost:8000
```

# License

MIT License — [LICENSE](./LICENSE) を参照。

模型の生成には以下のオープンデータを利用しています。アプリの公開や生成物の
頒布には出典明記が必要です。

- [地理院タイル（標高タイル）](https://maps.gsi.go.jp/development/ichiran.html) — 国土地理院
- [Project PLATEAU](https://www.mlit.go.jp/plateau/) — 国土交通省
- [高解像度土地利用土地被覆図](https://www.eorc.jaxa.jp/ALOS/jp/dataset/lulc_j.htm) — JAXA
- [20万分の1日本シームレス地質図V2](https://gbank.gsj.jp/seamless/) — 産総研地質調査総合センター
- [OpenStreetMap](https://www.openstreetmap.org/copyright) — © OpenStreetMap contributors, ODbL（地図表示のみ）
