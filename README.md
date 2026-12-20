# 3d-footprint

A web app that turns a GPX track into a 3D-printable model. Multi-colour
printing is supported.

日本語版は [README_ja.md](./README_ja.md) を参照してください。

# Formats

Input:

- **GPX** — the track the model is built around (up to 20 MB)

Output:

- **3MF** — multi-colour, one file. With colour mixing (beta) on, it also
  carries the filament assignment: the 2–8 colours you have loaded, alternated
  layer by layer to make the ones you don't (for ColorMix in PrusaSlicer 2.9.6
  or later; choose "Open as project")
- **STL** — single colour, one file
- **ZIP of STL** — one STL per colour, for multi-material printing
- **GLB** — the in-browser preview (served by the API)

# How to Install

```bash
git clone https://github.com/FullteaR/3d-footprint.git
cd 3d-footprint
docker compose up --build
# http://localhost:8000
```

# License

MIT License — see [LICENSE](./LICENSE).

The generated models are built from open data that requires attribution when
the app or its output is published or distributed:

- [GSI elevation tiles](https://maps.gsi.go.jp/development/ichiran.html) — Geospatial Information Authority of Japan
- [Project PLATEAU](https://www.mlit.go.jp/plateau/) — Ministry of Land, Infrastructure, Transport and Tourism
- [JAXA High-Resolution Land Use and Land Cover Map](https://www.eorc.jaxa.jp/ALOS/en/dataset/lulc_e.htm) — JAXA
- [Seamless Digital Geological Map of Japan V2 (1:200,000)](https://gbank.gsj.jp/seamless/) — Geological Survey of Japan, AIST
- [OpenStreetMap](https://www.openstreetmap.org/copyright) — © OpenStreetMap contributors, ODbL (map display only)
