"""GSJ 20万分の1日本シームレス地質図V2 — where the ground is volcanic rock.

Land cover says a place is bare, not what it is bare *of*: 伊豆大島の裏砂漠 is
black scoria and 九十九里浜 is sand, and both PLATEAU and JAXA file them under
the same class. The rock underneath tells them apart. The map is published as
flat-coloured z13 tiles (~15 m/px) whose colours each belong to exactly one
legend entry, so a pixel's colour *is* its rock class; painting stays in
coloring.py and this module is a pure data source.
"""
from __future__ import annotations

from . import cache as disk_cache, report

import io
import math
import threading

import numpy as np
import requests
from PIL import Image

from ..config import DATA_DIR
from .net import atomic_write_bytes, session
from .parallel import thread_map

TILE_URL = "https://gbank.gsj.jp/seamless/v2/api/1.3.1/tiles/{z}/{y}/{x}.png?layer=g"
ZOOM = 13  # the finest the map is published at
TILE_SIZE = 256

# Legend colours of Quaternary lava and pyroclastics (溶岩・火砕岩), whatever the
# rock: at 桜島, 浅間山, 草津白根, 阿蘇, 十勝岳 and 御嶽山 they underlie 93-100%
# of the bare ground. They don't say what colour it is — the same andesite is dark
# on 桜島 and bleached on 草津白根 — only that it is its own material, to be given
# its own filament. Large ignimbrite sheets (大規模火砕流) are left out: those are
# the plains cities like 鹿児島 stand on, where bare ground is a building site.
VOLCANIC_ROCK = (
    0x70658F, 0x869DC8, 0x818FBA, 0x7B81AB, 0x76739D,  # 玄武岩
    0x9D5B1D, 0xC19720, 0xB9891D, 0xB07A1A, 0xA86B17,  # 粗面安山岩
    0xAA3F7E, 0xB67BA3, 0xB36C99, 0xB05D90, 0xAD4E87,  # アルカリ玄武岩・粗面玄武岩
    0xCB4800, 0xF7C707, 0xE7A100, 0xD59400, 0xD07100,  # 安山岩・玄武岩質安山岩
    0xD93332, 0xFFDD78, 0xF9C270, 0xF29B76, 0xEB6161,  # デイサイト・流紋岩
    0xDED266, 0xE0C775, 0xE1BB82,  # 粗面岩
)


def _decode(png: bytes) -> np.ndarray:
    """PNG bytes -> (256, 256) 0xRRGGBB, 0 where the map is transparent."""
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"), dtype=np.uint32)
    return np.where(a[..., 3] > 0, a[..., 0] << 16 | a[..., 1] << 8 | a[..., 2], 0)


def volcanic_rock(lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """For each point (lons[i], lats[i]): is it mapped as Quaternary lava?

    Only the tiles under the points are fetched. A tile that can't be had reads
    as False, so the caller's land cover stands there.
    """
    n = 2**ZOOM * TILE_SIZE
    px = ((lons + 180.0) / 360.0 * n).astype(np.int64)
    py = ((1.0 - np.arcsinh(np.tan(np.radians(lats))) / math.pi) / 2.0 * n).astype(np.int64)
    out = np.zeros(lons.shape, bool)
    tiles, which = np.unique(
        np.stack([px // TILE_SIZE, py // TILE_SIZE]), axis=1, return_inverse=True)
    which = which.ravel()
    # A server that is down would otherwise cost one timeout per tile.
    down = threading.Event()

    def fetch(x: int, y: int) -> np.ndarray | None:
        cache = DATA_DIR / "gsj_geology" / str(ZOOM) / str(x) / f"{y}.png"
        if (data := disk_cache.read_bytes(cache)) is not None:
            return _decode(data)
        if down.is_set():
            return None
        try:
            resp = session().get(TILE_URL.format(z=ZOOM, x=x, y=y), timeout=20)
            resp.raise_for_status()
        except requests.RequestException:
            down.set()
            report.warn("geology")
            return None
        try:
            rock = _decode(resp.content)
        except OSError:
            report.warn("geology", "parse_failed")
            return None
        atomic_write_bytes(cache, resp.content)
        return rock

    for i, rock in enumerate(thread_map(fetch, tiles.T.tolist(), 8)):
        if rock is not None:
            m = which == i
            out[m] = np.isin(rock[py[m] % TILE_SIZE, px[m] % TILE_SIZE], VOLCANIC_ROCK)
    return out
