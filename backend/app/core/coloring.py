"""Terrain coloring: PLATEAU land use (luse), painted as it stands.

One source and no post-processing, bar the one exception below. The PLATEAU
data catalog maps the DEM grid's bbox to per-city luse CityGML files (one
2nd-level JIS mesh each); every file's LandUse parcels (都市計画基礎調査の土地
利用現況) are stream-parsed once into a compact npz of polygon rings + class
code, then rasterized straight onto the DEM grid in document order. The
official class codes (codelists/Common_landUseType.xml) map to a small print
palette.

Parcels of unknown class (231 不明) and cells no parcel covers fall through
to the JAXA HRLULC fallback (jaxa.py), painted just as literally. So do the
cells of a weak class (WEAK_CLASSES): a handful of luse codes draw a property
line rather than a surface, and there the fallback is the one source that can
say what is actually on the ground. Everywhere else JAXA still never overrides
a PLATEAU-classified cell. Cells neither source classifies keep the "terrain"
label, i.e. the plain user-picked terrain colour. No smoothing, no sea
stamping, no DEM-based corrections anywhere.

Bare ground is the one class split further, because it is two materials: where
the geological map (geology.py) has volcanic rock under ground JAXA sees as
bare, it is lava and scoria rather than sand, and gets the "lava" layer.

The one optional post-process is `generalize`, and it is about the printer, not
the data: it dissolves colour features finer than a requested print size, so
what is left is big enough to actually print.
"""
from __future__ import annotations

from . import cache as disk_cache, report

import hashlib

import numpy as np
import requests
from lxml import etree
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter, label as ndlabel

from ..config import DATA_DIR
from . import geology, jaxa, safexml
from .net import atomic_savez, session
from .parallel import process_map
from .plateau import fetch_datacatalog_cities, unique_files
from .terrain import ElevationGrid

# Common_landUseType class code -> print category (= colour layer in export).
LUSE_CATEGORY: dict[int, str] = {
    204: "water",   # 水面（河川、湖沼、ため池、用水路、濠、運河）
    203: "forest",  # 山林（樹林地）
    217: "forest",  # 公共空地（公園・緑地、広場、運動場、墓園）
    220: "forest",  # その他①（ゴルフ場）
    201: "field",   # 田（水田）
    202: "field",   # 畑（樹園地、採草地等）
    219: "field",   # 農林漁業施設用地
    260: "field",   # 農地（田・畑の区分なし）
    211: "urban",   # 住宅用地
    212: "urban",   # 商業用地
    213: "urban",   # 工業用地
    214: "urban",   # 公益施設用地
    216: "urban",   # 交通施設用地（運輸倉庫施設）
    218: "urban",   # その他公的施設用地（防衛施設）
    222: "urban",   # その他③（平面駐車場）
    251: "urban",   # 可住地
    261: "urban",   # 宅地（住宅・商業等の区分なし）
    264: "urban",   # 建築敷地
    215: "road",    # 道路用地（道路、駅前広場等）
    262: "road",    # 道路・鉄軌道敷
    205: "bare",    # その他自然地（原野、荒れ地、低湿地、河川敷、海浜等）
    221: "bare",    # その他②（太陽光発電）
    223: "bare",    # その他④（建物跡地、資材置場、造成中の土地、法面）
    224: "bare",    # 低未利用土地（空地、空家等）
    252: "bare",    # 非可住地
    263: "bare",    # 空地（その他①～④の区分なし）
    # 231 不明, 265 その他 and anything unlisted stay unclassified. Nothing maps
    # to "wetland": 205 lumps 低湿地 in with 原野・荒れ地・河川敷・海浜, so luse
    # cannot name a wetland and only JAXA (class 13) ever paints that layer.
}

UNCLASSIFIED = "terrain"  # cells luse doesn't classify = plain terrain colour
# Palette order is `generalize`'s last tie-break, so a new layer goes on the
# end: adding one can't change how the existing ones resolve against each other.
_PALETTE = [UNCLASSIFIED, "water", "forest", "field", "urban", "road", "bare",
            "wetland", "lava"]
_IDX = {name: i for i, name in enumerate(_PALETTE)}
_HOLE = 1  # ring-code sentinel for interior rings (real classes are >= 201)

# Classes that draw an owner rather than a surface. 214 公益施設用地 is one
# parcel for 皇居 (1.15 km2, 吹上御苑 and the inner moats inside it), one for
# 明治神宮の杜, one for 愛宕山 — and also one per school, city hall and
# hospital. Painting the whole class 市街地 loses the first kind; painting it
# 緑 would lose the second. So a weak class defers to JAXA, which reads the
# ground and separates them: over 389 parcels of central Tokyo, 340 come back
# under 10% forest and stay built-up, while 皇居 reads 62% forest and 明治神宮
# 87%. The luse category is kept as the answer for wherever JAXA is silent.
WEAK_CLASSES: dict[int, str] = {214: "urban"}
# Painted in place of the category so `category_grid` can tell a weak cell from
# a firm one. Above the palette and inside `_paint`'s 8-bit canvas.
_WEAK_IDX = {code: 255 - i for i, code in enumerate(WEAK_CLASSES)}
_WEAK_MIN = min(_WEAK_IDX.values(), default=256)
_WEAK_BACK = np.zeros(256, np.uint8)   # sentinel -> the category it falls back to
for _code, _sentinel in _WEAK_IDX.items():
    _WEAK_BACK[_sentinel] = _IDX[WEAK_CLASSES[_code]]

_LANDUSE_TAG = "{http://www.opengis.net/citygml/landuse/2.0}LandUse"
_CLASS_TAG = "{http://www.opengis.net/citygml/landuse/2.0}class"
_POLYGON_TAG = "{http://www.opengis.net/gml}Polygon"
_EXTERIOR_TAG = "{http://www.opengis.net/gml}exterior"
_INTERIOR_TAG = "{http://www.opengis.net/gml}interior"
_POSLIST_TAG = "{http://www.opengis.net/gml}posList"


def _mesh2_codes(bbox: tuple[float, float, float, float]) -> list[str]:
    """2nd-level (6-digit) JIS mesh codes covering a bbox."""
    min_lon, min_lat, max_lon, max_lat = bbox
    codes = []
    for i in range(int(min_lat * 12), int(max_lat * 12) + 1):    # lat in 1/12 deg
        for j in range(int(min_lon * 8), int(max_lon * 8) + 1):  # lon in 1/8 deg
            p, q = divmod(i, 8)
            u, v = divmod(j, 8)
            codes.append(f"{p:02d}{u - 100:02d}{q}{v}")
    return codes


def _luse_files(bbox: tuple[float, float, float, float]) -> list[tuple[str, str]]:
    """(mesh_code, url) of every luse CityGML covering the bbox.

    A city overlapping any queried mesh returns its whole file list, so entries
    are filtered back to the wanted meshes (8-digit 3rd-level codes match by
    their 6-digit prefix). Same-mesh files from different cities usually hold
    identical mesh-wide content; painting them all is redundant but harmless,
    and stays correct if a city's file only covers its own territory.
    """
    codes = _mesh2_codes(bbox)
    wanted = set(codes)
    files: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for city in fetch_datacatalog_cities(codes):
        for entry in city.get("files", {}).get("luse", []) or []:
            code, url = str(entry.get("code")), entry.get("url")
            if url and (code in wanted or code[:6] in wanted) and (code, url) not in seen:
                seen.add((code, url))
                files.append((code, url))
    return files


def _parse_luse(stream) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stream-parse LandUse parcels from GML.

    Returns ``(coords, starts, codes, feats)``: ring vertices (N, 2) as
    lon/lat, ring offsets into it (R+1,), per-ring code (R,) — the parcel's
    class on exterior rings, the `_HOLE` sentinel on interior rings — and
    per-parcel ring offsets (F+1,). Parcels that have holes are emitted before
    simple ones, so a parcel sitting inside another's hole is painted after
    the hole punched it and survives the painter's algorithm.
    """
    with_holes: list[list[tuple[int, np.ndarray]]] = []
    simple: list[list[tuple[int, np.ndarray]]] = []
    for _, el in safexml.iterparse(stream, _LANDUSE_TAG):
        cl = el.find(_CLASS_TAG)
        try:
            code = int(cl.text) if cl is not None and cl.text else 0
        except ValueError:
            code = 0
        rings: list[tuple[int, np.ndarray]] = []
        for poly in el.iter(_POLYGON_TAG):
            for wrap_tag, value in ((_EXTERIOR_TAG, code), (_INTERIOR_TAG, _HOLE)):
                for wrap in poly.findall(wrap_tag):
                    for pos in wrap.iter(_POSLIST_TAG):
                        vals = np.asarray((pos.text or "").split(), dtype=np.float64)
                        # PLATEAU posLists are (lat lon height) tuples; the
                        # modulo is a guard for the rare 2-D export.
                        step = 3 if vals.size % 3 == 0 else 2
                        lat, lon = vals[0::step], vals[1::step]
                        m = min(lat.size, lon.size)
                        if m >= 3:
                            rings.append((value, np.column_stack([lon[:m], lat[:m]])))
        el.clear()
        if rings:
            (with_holes if any(v == _HOLE for v, _ in rings) else simple).append(rings)

    parcels = with_holes + simple
    if not parcels:
        return (np.empty((0, 2)), np.zeros(1, np.int64),
                np.empty(0, np.uint16), np.zeros(1, np.int64))
    flat = [ring for parcel in parcels for ring in parcel]
    coords = np.vstack([r for _, r in flat])
    starts = np.concatenate([[0], np.cumsum([len(r) for _, r in flat])]).astype(np.int64)
    codes = np.array([v for v, _ in flat], np.uint16)
    feats = np.concatenate([[0], np.cumsum([len(p) for p in parcels])]).astype(np.int64)
    return coords, starts, codes, feats


def _rings_cache_path(code: str, url: str):
    key = hashlib.sha1(url.encode()).hexdigest()[:16]
    return DATA_DIR / "plateau_luse" / f"{code}_{key}.npz"


def _load_rings(code: str, url: str):
    """Parsed rings of one luse file, cached as npz (the GML parse is the slow bit)."""
    cache = _rings_cache_path(code, url)
    if (z := disk_cache.load_npz(cache)) is not None:
        return z["coords"], z["starts"], z["codes"], z["feats"]
    try:
        with session().get(url, stream=True, timeout=300) as resp:
            resp.raise_for_status()
            resp.raw.decode_content = True
            coords, starts, codes, feats = _parse_luse(resp.raw)
    except (requests.RequestException, OSError, ValueError, etree.LxmlError):
        report.warn("landuse")
        return None
    atomic_savez(cache, coords=coords, starts=starts, codes=codes, feats=feats)
    return coords, starts, codes, feats


def _warm_rings(code: str, url: str) -> bool:
    """Parse-worker job: ensure one luse file's npz cache exists (True on success)."""
    return _load_rings(code, url) is not None


# Salt the painted-grid memo with the code->category mapping so editing the
# mapping (or the palette, or which classes are weak) invalidates memoized
# grids but not the parsed rings.
_MAP_SALT = hashlib.sha1(repr((sorted(LUSE_CATEGORY.items()), _PALETTE,
                               sorted(WEAK_CLASSES.items()))).encode()).hexdigest()[:8]


def _paint(grid: ElevationGrid, files: list[tuple[str, str]]) -> tuple[np.ndarray, bool]:
    """Rasterize the files' parcels onto the grid -> (palette-index grid, all_loaded)."""
    nx, ny = grid.lons.size, grid.lats.size
    # Pixel (col j, row i) == grid node (lons[j], lats[i]); rows follow the
    # ascending-lat grid order and PIL clips anything outside the canvas.
    sx = (nx - 1) / (grid.lons[-1] - grid.lons[0])
    sy = (ny - 1) / (grid.lats[-1] - grid.lats[0])
    img = Image.new("L", (nx, ny), 0)
    draw = ImageDraw.Draw(img)

    # Download + parse every uncached luse file on the process pool first
    # (per-file independent, CPU-heavy); the paint below then runs off the
    # caches, in the exact same file order as before.
    files = unique_files(files, _rings_cache_path)
    fresh = [f for f in files if not _rings_cache_path(*f).is_file()]
    failed = {f for f, ok in zip(fresh, process_map(_warm_rings, fresh)) if not ok}

    all_loaded = True
    seen: set[bytes] = set()
    for code, url in files:
        rings = None if (code, url) in failed else _load_rings(code, url)
        if rings is None:
            all_loaded = False
            continue
        coords, starts, codes, feats = rings
        if not len(codes):
            continue
        # Each city's dataset usually repeats the identical mesh-wide file;
        # painting byte-identical parcel sets again would only cost time.
        digest = hashlib.sha1(coords.tobytes() + codes.tobytes()).digest()
        if digest in seen:
            continue
        seen.add(digest)
        xs = (coords[:, 0] - grid.lons[0]) * sx
        ys = (coords[:, 1] - grid.lats[0]) * sy
        for f in range(len(feats) - 1):
            r0, r1 = int(feats[f]), int(feats[f + 1])
            code_i = int(codes[r0])
            idx = _IDX[LUSE_CATEGORY.get(code_i, UNCLASSIFIED)]
            if idx == 0:
                continue  # 不明 (231) / unmapped class: leave unclassified
            idx = _WEAK_IDX.get(code_i, idx)
            for r in range(r0, r1):
                a, b = int(starts[r]), int(starts[r + 1])
                draw.polygon(
                    list(zip(xs[a:b], ys[a:b])),
                    fill=0 if codes[r] == _HOLE else idx,
                )
    return np.asarray(img), all_loaded


def _plateau_index_grid(grid: ElevationGrid) -> np.ndarray | None:
    """(ny, nx) palette-index grid from PLATEAU luse.

    0 = unclassified; an index at or above `_WEAK_MIN` is a weak class's
    sentinel, for `category_grid` to resolve against JAXA.

    None when no luse file covers the bbox at all. The painted grid is
    memoized per (bbox, shape, file set), so the preview loop repaints only
    when the area or resolution actually changes; a partial paint (some file
    failed to download) is returned but not memoized, so a later request can
    heal the gap.
    """
    bbox = (float(grid.lons[0]), float(grid.lats[0]),
            float(grid.lons[-1]), float(grid.lats[-1]))
    files = _luse_files(bbox)
    if not files:
        report.warn("landuse", "no_coverage")
        return None

    ny, nx = grid.lats.size, grid.lons.size
    key = hashlib.sha1("|".join(
        [",".join(f"{v:.9f}" for v in bbox), f"{ny}x{nx}", _MAP_SALT]
        + sorted(url for _, url in files)
    ).encode()).hexdigest()[:16]
    memo = DATA_DIR / "plateau_luse" / f"grid_{key}.npz"
    if (d := disk_cache.load_npz(memo)) is not None:
        return d["classes"]
    idx, all_loaded = _paint(grid, files)
    if not all_loaded:
        return idx if idx.any() else None
    atomic_savez(memo, classes=idx)
    return idx


def generalize(cats: np.ndarray, min_size_cells: float) -> np.ndarray:
    """Drop colour features finer than `min_size_cells`, keeping borders smooth.

    The label grid is as fine as the DEM (a cell is a fraction of a mm on the
    print), so raw land use paints speckles and hairline slivers far below what
    a multi-material printer can lay down. Each category's indicator is blurred
    with a Gaussian of half the wanted size and the winner is taken per cell —
    the cartographer's generalisation, not a downsample: a patch smaller than
    the kernel loses the vote and dissolves into its surroundings, while what
    survives keeps a border that runs where the data says, only smoother.

    Blurring the labels (rather than voting them into blocks) is what keeps the
    result off the grid: level sets of a smooth field are curves, so borders
    round off at roughly `min_size_cells`/2 instead of stepping along cell
    edges, and a genuinely straight border (reclaimed coast, urban parcel)
    stays straight because blurring a straight edge does not move it.

    Ties go to a classified category over the plain terrain colour (the
    land-use colour is the informative half); remaining ties follow palette
    order, so the result is deterministic. `min_size_cells` <= 1 is a no-op —
    nothing on the grid is finer than one cell.
    """
    if min_size_cells <= 1:
        return cats
    order = [c for c in _PALETTE if c != UNCLASSIFIED] + [UNCLASSIFIED]
    labels = [c for c in order if (cats == c).any()]
    if len(labels) < 2:
        return cats
    # An isolated patch survives the vote at about 2 sigma across, a stripe at
    # about 1.35 sigma wide, so sigma = half the wanted size sets the floor.
    field = np.stack([
        gaussian_filter((cats == c).astype(np.float32), min_size_cells / 2.0,
                        mode="nearest")
        for c in labels
    ])
    won = np.argmax(field, axis=0)

    # Where three categories meet, the winner can flip for a cell or two before
    # the third field fades — a speck the vote alone won't catch. Collect
    # everything under a quarter of the wanted area (well below a legitimate
    # feature) and hand each of those cells the label of the nearest cell that
    # is not itself a speck: a speck always dissolves into a region it actually
    # touches, so the sweep can't just relabel it or leave a new island behind.
    # Diagonal-only contact counts as a separate patch, so specks hanging off a
    # corner go too — those are the pinch points that make a solid non-manifold.
    min_area = max(2, int((min_size_cells / 2.0) ** 2))
    speck = np.zeros(won.shape, bool)
    for k in range(len(labels)):
        patches, n = ndlabel(won == k)
        if n:
            small = np.flatnonzero(np.bincount(patches.ravel())[1:] < min_area) + 1
            if small.size:
                speck |= np.isin(patches, small)
    if speck.any() and not speck.all():
        near = distance_transform_edt(speck, return_indices=True)[1]
        won[speck] = won[near[0][speck], near[1][speck]]
    return np.asarray(labels, dtype=cats.dtype)[won]


def _mark_lava(idx: np.ndarray, classes: np.ndarray, grid: ElevationGrid) -> np.ndarray:
    """Bare ground -> "lava" where it is exposed volcanic rock.

    JAXA has to agree the cell is bare: PLATEAU's 205 その他自然地 is one parcel
    for the whole of 大島's caldera, grassland and scrub included, and only the
    part JAXA reads as bare (its 10 and the rock shore, 15) is the black
    裏砂漠 of the aerial photo.
    """
    bare = [cls for cls, cat in jaxa.CLASS_CATEGORY.items()
            if cat == "bare" and cls != jaxa.SOLAR_PANEL]
    rows, cols = np.nonzero((idx == _IDX["bare"]) & np.isin(classes, bare))
    if not rows.size:
        return idx
    lava = geology.volcanic_rock(grid.lons[cols], grid.lats[rows])
    idx = idx.copy()
    idx[rows[lava], cols[lava]] = _IDX["lava"]
    return idx


def category_grid(grid: ElevationGrid) -> np.ndarray | None:
    """(ny, nx) print-category labels for the DEM grid.

    PLATEAU luse wherever it classifies a cell firmly; JAXA HRLULC fills the
    cells PLATEAU leaves unclassified, plus the cells of a weak class, where
    luse names an owner and not a surface (WEAK_CLASSES). Cells neither source
    classifies keep the "terrain" label; None when neither source covers the
    bbox at all (plain single-colour terrain). Bare ground is then told apart
    from exposed lava (`_mark_lava`).
    """
    nx, ny = grid.lons.size, grid.lats.size
    if nx < 2 or ny < 2:
        return None
    idx = _plateau_index_grid(grid)
    # Cells of a weak class (see WEAK_CLASSES) carry a sentinel rather than a
    # category, and go to JAXA like an unpainted cell would.
    back = None if idx is None else _WEAK_BACK[idx]
    classes = None
    if (idx is None or (idx == 0).any() or (back is not None and back.any())
            or (idx == _IDX["bare"]).any()):
        classes = jaxa.class_grid(grid)
        if classes is not None:
            lut = np.zeros(256, np.uint8)
            for cls, cat in jaxa.CLASS_CATEGORY.items():
                lut[cls] = _IDX[cat]
            fill = lut[classes]
            idx = (fill if idx is None
                   else np.where((idx == 0) | (back > 0), fill, idx))
    if idx is None:
        return None
    # A weak cell JAXA had no reading for (no data, or no tile at all — the
    # sentinel is then still standing) keeps its luse class after all.
    if back is not None:
        idx = np.where((back > 0) & ((idx == 0) | (idx >= _WEAK_MIN)), back, idx)
    if classes is not None:
        idx = _mark_lava(idx, classes, grid)
    return np.asarray(_PALETTE, dtype="<U8")[idx]
