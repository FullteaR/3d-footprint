"""Colour mixing: printing more colours than the printer holds filaments.

PrusaSlicer's ColorMix (2.9.6+) prints a *virtual extruder* by switching
between real filaments layer by layer; from a little way off the stripes read
as one colour. A model asks for one by shipping the recipe in
`Metadata/Prusa_Slicer_full_spectrum.json` and giving its parts the virtual
extruder's number. This module works out the recipes; export.py writes them.

The catch is that only a *slope* shows the stripes. A level surface is one
layer, so it comes out in whichever filament happens to be on top — and a
relief map is mostly looked at from above. So a colour is blended only as far
as the ground it covers is steep enough to show it: every recipe is scored on
the land it will actually cover, and flat land gets a plain filament.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np

MIN_FILAMENTS, MAX_FILAMENTS = 2, 8   # 8 = the most tools a Prusa printer has

# Virtual extruders are numbered from above any real printer's last tool.
# PrusaSlicer renumbers them itself when they collide with the printer's own
# extruders, but on import it does that to painted triangles only — a part
# assigned "6" would silently turn into the sixth real filament.
FIRST_VIRTUAL_ID = MAX_FILAMENTS + 1

# Whole layers per repeat, so the stripes stay short: PrusaSlicer deals a
# 3:1 blend out over four layers, and a longer cycle starts to show.
_PAIRS = ((1, 1), (2, 1), (1, 2), (3, 1), (1, 3))
_TRIPLES = ((1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2))

_LAYER_MM = 0.2      # the layer height the stripes are judged at
_STRIPE_MM = 1.0     # a repeat wider than this (seen from above) reads as bands

# The prediction below has a median error of ~5.7 ΔE2000 against real prints,
# so a blend that wins by less than that has not been shown to win at all —
# and it costs a filament change on every layer.
_MIN_GAIN = 5.0


@dataclass(frozen=True)
class Recipe:
    """What one colour layer is printed with: (filament, parts) pairs, 1-based."""
    parts: tuple[tuple[int, int], ...]

    @property
    def is_blend(self) -> bool:
        return len(self.parts) > 1

    @property
    def cycle(self) -> int:
        return sum(n for _, n in self.parts)


@dataclass(frozen=True)
class MixPlan:
    filaments: tuple[str, ...]        # hex per real extruder, in slot order
    recipes: dict[str, Recipe]        # per colour label
    colors: dict[str, str]            # per colour label, as it should print

    def _blends(self) -> list[Recipe]:
        """Distinct blends; labels sharing a recipe share a virtual extruder."""
        return list(dict.fromkeys(r for r in self.recipes.values() if r.is_blend))

    def extruder_of(self, label: str) -> int:
        recipe = self.recipes[label]
        if not recipe.is_blend:
            return recipe.parts[0][0]
        return FIRST_VIRTUAL_ID + self._blends().index(recipe)

    def summary(self) -> dict[str, dict]:
        """Per label, the printed colour and its [filament, parts] pairs."""
        return {
            label: {"color": self.colors[label], "parts": [list(p) for p in r.parts]}
            for label, r in self.recipes.items()
        }

    def to_json(self) -> str:
        return json.dumps({
            "version": 1,
            "physical_extruders": [
                {"id": i, "color": c} for i, c in enumerate(self.filaments, 1)
            ],
            "virtual_extruders": [
                {
                    "id": FIRST_VIRTUAL_ID + i,
                    "kind": "fullspectrum",
                    "color": _blend_hex(r, self.filaments),
                    "components": [
                        {"extruder": e, "ratio": n / r.cycle} for e, n in r.parts
                    ],
                }
                for i, r in enumerate(self._blends())
            ],
        }, indent=1)


def parse_filaments(value: str) -> tuple[str, ...]:
    """"#rrggbb,#rrggbb,…" in slot order -> hex colours; empty = no mixing."""
    if not value.strip():
        return ()
    colors = tuple(c.strip().lower() for c in value.split(","))
    if not all(re.fullmatch(r"#[0-9a-f]{6}", c) for c in colors):
        raise ValueError("フィラメントの色は #rrggbb をカンマ区切りで指定してください")
    if not MIN_FILAMENTS <= len(colors) <= MAX_FILAMENTS:
        raise ValueError(
            f"フィラメントは{MIN_FILAMENTS}〜{MAX_FILAMENTS}本で指定してください")
    return colors


def plan_mix(bodies, targets: dict[str, str], filaments: tuple[str, ...]) -> MixPlan:
    """Pick a recipe for every colour label the bodies use."""
    candidates = [Recipe(((i, 1),)) for i in range(1, len(filaments) + 1)]
    for size, ratios in ((2, _PAIRS), (3, _TRIPLES)):
        candidates += [
            Recipe(tuple(zip(combo, ratio)))
            for combo in combinations(range(1, len(filaments) + 1), size)
            for ratio in ratios
        ]
    recipes, colors = {}, {}
    for label, (slopes, areas) in sorted(_ground(bodies).items()):
        target = _lab(targets[label])
        plain_miss = [_delta_e(_lab(c), target) for c in filaments]

        def cost(recipe: Recipe) -> float:
            if not recipe.is_blend:
                return plain_miss[recipe.parts[0][0] - 1]
            # Where the repeat is short enough the blend is what is seen;
            # elsewhere it is bands of the filaments it is made of.
            shown = _share(slopes, areas, recipe.cycle * _LAYER_MM / _STRIPE_MM)
            blended = _delta_e(_lab(_blend_hex(recipe, filaments)), target)
            banded = sum(n * plain_miss[e - 1] for e, n in recipe.parts) / recipe.cycle
            return shown * blended + (1 - shown) * banded + _MIN_GAIN

        recipes[label] = best = min(candidates, key=cost)
        colors[label] = _blend_hex(best, filaments)
    return MixPlan(tuple(filaments), recipes, colors)


def _ground(bodies) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per label: the slope (rise/run) and the plan area of its upward faces."""
    found: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for body in bodies:
        labels = body.face_labels()
        corners = body.mesh.vertices[body.mesh.faces]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        up = normal[:, 2]
        run = np.hypot(normal[:, 0], normal[:, 1])
        # Walls have no plan area to speak of, and a rounding error's worth
        # would divide into an absurd slope.
        seen = up > 1e-9
        for label in np.unique(labels):
            mask = seen & (labels == label)
            found.setdefault(str(label), []).append(
                (run[mask] / up[mask], up[mask] / 2))
    return {
        label: tuple(np.concatenate(column) for column in zip(*chunks))
        for label, chunks in found.items()
    }


def _share(slopes: np.ndarray, areas: np.ndarray, steepness: float) -> float:
    total = float(areas.sum())
    return float(areas[slopes >= steepness].sum()) / total if total > 0 else 0.0


# ---- colour prediction -----------------------------------------------------
#
# A port of prusa_fdm_mixer (https://github.com/prusa3d/PrusaSlicer,
# bundled_deps/prusa_fdm_mixer), so the preview shows the colour PrusaSlicer
# will. The constants are its empirical fit, not ours to tune.
#
# Copyright (c) Prusa Research s.r.o. — MIT License:
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

_WHITE = (95.047, 100.0, 108.883)
_TO_XYZ = ((0.4124564, 0.3575761, 0.1804375),
           (0.2126729, 0.7151522, 0.0721750),
           (0.0193339, 0.1191920, 0.9503041))
_FROM_XYZ = ((3.2404542, -1.5371385, -0.4985314),
             (-0.9692660, 1.8760108, 0.0415560),
             (0.0556434, -0.2040259, 1.0572252))


def _linear(channel: int) -> float:
    c = channel / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _channel(linear: float) -> int:
    c = min(max(linear, 0.0), 1.0)
    v = 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
    return min(max(math.floor(v * 255.0 + 0.5), 0), 255)


def _rgb(value: str) -> tuple[int, int, int]:
    return int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16)


@lru_cache(maxsize=4096)
def _lab(value: str) -> tuple[float, float, float]:
    rgb = [_linear(c) for c in _rgb(value)]
    fx, fy, fz = (
        math.cbrt(t) if t > 0.008856 else 7.787 * t + 16 / 116
        for t in (
            sum(m * c for m, c in zip(row, rgb)) * 100.0 / white
            for row, white in zip(_TO_XYZ, _WHITE)
        )
    )
    return 116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)


def _lab_to_hex(L: float, a: float, b: float) -> str:
    fy = (L + 16.0) / 116.0
    xyz = [
        white * (f ** 3 if f > 0.206893 else (f - 16 / 116) / 7.787) / 100.0
        for white, f in zip(_WHITE, (a / 500.0 + fy, fy, fy - b / 200.0))
    ]
    return "#%02x%02x%02x" % tuple(
        _channel(sum(m * c for m, c in zip(row, xyz))) for row in _FROM_XYZ)


def _blend_hex(recipe: Recipe, filaments: tuple[str, ...]) -> str:
    return mix_colors(tuple(
        (filaments[e - 1], n / recipe.cycle) for e, n in recipe.parts))


@lru_cache(maxsize=4096)
def mix_colors(parts: tuple[tuple[str, float], ...]) -> str:
    """The colour filaments appear to make when layered in these ratios."""
    for value, ratio in parts:
        if ratio >= 0.9999:
            return value.lower()

    # Yule–Nielsen base, n = 3.
    base = "#%02x%02x%02x" % tuple(
        _channel(sum(_linear(_rgb(v)[i]) ** (1 / 3) * r for v, r in parts) ** 3)
        for i in range(3)
    )
    L, a, b = _lab(base)

    # Corrections peak at equal parts and vanish towards a pure filament.
    n = len(parts)
    weight = min(max(math.prod(r for _, r in parts) * n ** n, 0.0), 1.0)
    strength = weight * 1.375

    lightness = [_lab(v)[0] for v, _ in parts]
    gap = max(lightness) - min(lightness)
    L += (-0.0477 * gap - 2.112 - 0.060 * max(gap - 15.0, 0.0)) * strength

    chroma = math.hypot(a, b)
    if chroma >= 0.01:
        scale = max(0.0, chroma + (0.2780 * L - 15.580) * strength) / chroma
        a, b = a * scale, b * scale

    chroma = math.hypot(a, b)
    hue = math.degrees(math.atan2(b, a)) % 360.0
    if chroma >= 1.0 and 180.0 <= hue < 240.0:
        hue = math.radians(hue + 10.38 * (1.0 - abs(hue - 210.0) / 30.0) * weight)
        a, b = chroma * math.cos(hue), chroma * math.sin(hue)
    return _lab_to_hex(L, a, b)


def _delta_e(lab1, lab2) -> float:
    """CIEDE2000."""
    (L1, a1, b1), (L2, a2, b2) = lab1, lab2
    c7 = ((math.hypot(a1, b1) + math.hypot(a2, b2)) / 2) ** 7
    g = 0.5 * (1 - math.sqrt(c7 / (c7 + 25.0 ** 7)))
    a1, a2 = a1 * (1 + g), a2 * (1 + g)
    C1, C2 = math.hypot(a1, b1), math.hypot(a2, b2)
    h1 = math.degrees(math.atan2(b1, a1)) % 360.0
    h2 = math.degrees(math.atan2(b2, a2)) % 360.0

    if C1 * C2 == 0:
        dh, h = 0.0, h1 + h2
    elif abs(h2 - h1) <= 180:
        dh, h = h2 - h1, (h1 + h2) / 2
    else:
        dh = h2 - h1 - math.copysign(360.0, h2 - h1)
        h = (h1 + h2 + (360.0 if h1 + h2 < 360 else -360.0)) / 2

    L, C = (L1 + L2) / 2, (C1 + C2) / 2
    t = (1 - 0.17 * math.cos(math.radians(h - 30))
         + 0.24 * math.cos(math.radians(2 * h))
         + 0.32 * math.cos(math.radians(3 * h + 6))
         - 0.20 * math.cos(math.radians(4 * h - 63)))
    dL = (L2 - L1) / (1 + 0.015 * (L - 50) ** 2 / math.sqrt(20 + (L - 50) ** 2))
    dC = (C2 - C1) / (1 + 0.045 * C)
    dH = (2 * math.sqrt(C1 * C2) * math.sin(math.radians(dh / 2))
          / (1 + 0.015 * C * t))
    rc = 2 * math.sqrt(C ** 7 / (C ** 7 + 25.0 ** 7))
    rt = -rc * math.sin(math.radians(60 * math.exp(-(((h - 275) / 25) ** 2))))
    return math.sqrt(dL ** 2 + dC ** 2 + dH ** 2 + rt * dC * dH)
