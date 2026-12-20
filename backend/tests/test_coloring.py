"""Land-use colouring: the class maps, the GML parse, and generalisation.

`generalize` is the one piece of colour post-processing there is, and it is
about the printer rather than the data: it dissolves colour features finer than
a requested print size so what is left can actually be laid down.
"""
from __future__ import annotations

import io
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import requests
from PIL import Image

from app.core import coloring, geology, jaxa
from app.core.coloring import (
    LUSE_CATEGORY, UNCLASSIFIED, WEAK_CLASSES, _HOLE, _IDX, _PALETTE,
    _WEAK_IDX, _mesh2_codes, _parse_luse, category_grid, generalize,
)
from app.core.terrain import ElevationGrid

GML = """<?xml version="1.0" encoding="UTF-8"?>
<core:CityModel xmlns:core="http://www.opengis.net/citygml/2.0"
                xmlns:luse="http://www.opengis.net/citygml/landuse/2.0"
                xmlns:gml="http://www.opengis.net/gml">
  {members}
</core:CityModel>"""

MEMBER = """<core:cityObjectMember><luse:LandUse>
  <luse:class>{code}</luse:class>
  <luse:lod1MultiSurface><gml:MultiSurface><gml:surfaceMember>
    <gml:Polygon>
      <gml:exterior><gml:LinearRing><gml:posList>{outer}</gml:posList>
      </gml:LinearRing></gml:exterior>
      {holes}
    </gml:Polygon>
  </gml:surfaceMember></gml:MultiSurface></luse:lod1MultiSurface>
</luse:LandUse></core:cityObjectMember>"""

HOLE = """<gml:interior><gml:LinearRing><gml:posList>{ring}</gml:posList>
       </gml:LinearRing></gml:interior>"""


def ring(pts, z=True):
    """PLATEAU posLists are "lat lon height" tuples."""
    return " ".join(f"{lat} {lon}" + (" 0.0" if z else "") for lat, lon in pts)


SQUARE = [(35.0, 139.0), (35.0, 139.1), (35.1, 139.1), (35.1, 139.0), (35.0, 139.0)]
INNER = [(35.02, 139.02), (35.02, 139.08), (35.08, 139.08), (35.08, 139.02),
         (35.02, 139.02)]


def parse(members: str):
    return _parse_luse(io.BytesIO(GML.format(members=members).encode()))


# ---- class maps ------------------------------------------------------------

def test_every_luse_class_lands_in_the_palette():
    assert set(LUSE_CATEGORY.values()) <= set(_PALETTE)
    assert UNCLASSIFIED not in LUSE_CATEGORY.values()   # 231 不明 falls through


def test_every_jaxa_class_lands_in_the_palette():
    """JAXA is gap-fill only, but it is painted through the same palette."""
    assert set(jaxa.CLASS_CATEGORY.values()) <= set(_PALETTE)
    assert 0 not in jaxa.CLASS_CATEGORY                 # 0 is no-data


def test_the_water_and_road_classes_are_the_ones_expected():
    assert LUSE_CATEGORY[204] == "water"     # 水面
    assert LUSE_CATEGORY[203] == "forest"    # 山林
    assert LUSE_CATEGORY[211] == "urban"     # 住宅用地
    assert LUSE_CATEGORY[215] == "road"      # 道路用地
    assert 231 not in LUSE_CATEGORY          # 不明


# ---- mesh codes ------------------------------------------------------------

def test_a_tokyo_bbox_asks_for_the_right_mesh():
    """533946 is the 2nd-level mesh over Tokyo Station — a wrong formula here
    would fetch some other city's land use entirely."""
    assert _mesh2_codes((139.76, 35.68, 139.77, 35.69)) == ["533946"]


def test_a_bbox_spanning_a_mesh_edge_asks_for_both():
    """Meshes are 1/8 deg of longitude wide; 139.75 is one of the edges."""
    assert _mesh2_codes((139.74, 35.68, 139.76, 35.69)) == ["533945", "533946"]


# ---- GML parsing -----------------------------------------------------------

def test_parcels_come_back_as_rings_with_their_class():
    coords, starts, codes, feats = parse(
        MEMBER.format(code=204, outer=ring(SQUARE), holes=""))
    assert codes.tolist() == [204]
    assert len(feats) == 2 and len(starts) == 2
    assert coords.shape == (5, 2)
    # lon/lat order (the source is lat/lon), so it can be drawn on the grid.
    assert coords[0].tolist() == [139.0, 35.0]


def test_two_dimensional_poslists_are_read_too():
    coords, _, codes, _ = parse(
        MEMBER.format(code=203, outer=ring(SQUARE, z=False), holes=""))
    assert codes.tolist() == [203]
    assert coords[0].tolist() == [139.0, 35.0]


def test_interior_rings_are_marked_as_holes():
    _, _, codes, feats = parse(MEMBER.format(
        code=211, outer=ring(SQUARE), holes=HOLE.format(ring=ring(INNER))))
    assert codes.tolist() == [211, _HOLE]
    assert feats.tolist() == [0, 2]      # both rings belong to one parcel


def test_parcels_with_holes_are_painted_first():
    """A parcel sitting inside another's hole has to be drawn after the hole
    punched it, or the painter's algorithm erases it."""
    simple = MEMBER.format(code=204, outer=ring(INNER), holes="")
    holed = MEMBER.format(code=211, outer=ring(SQUARE),
                          holes=HOLE.format(ring=ring(INNER)))
    _, _, codes, _ = parse(simple + holed)
    assert codes.tolist() == [211, _HOLE, 204]


def test_an_unparsable_class_does_not_lose_the_parcel():
    _, _, codes, _ = parse(
        MEMBER.format(code="", outer=ring(SQUARE), holes=""))
    assert codes.tolist() == [0]        # unmapped -> painted as unclassified


def test_a_file_with_no_parcels_parses_to_nothing():
    coords, starts, codes, feats = parse("")
    assert len(codes) == 0 and len(coords) == 0
    assert starts.tolist() == [0] and feats.tolist() == [0]


def test_degenerate_rings_are_dropped():
    two_points = ring([(35.0, 139.0), (35.1, 139.1)])
    _, _, codes, _ = parse(MEMBER.format(code=204, outer=two_points, holes=""))
    assert len(codes) == 0


# ---- generalisation --------------------------------------------------------

def checkerboard(n=40):
    yy, xx = np.mgrid[0:n, 0:n]
    return np.where((yy // 4 + xx // 4) % 2 == 0, "water", "forest").astype("<U8")


def test_generalize_is_a_no_op_below_one_cell():
    """Nothing on the grid is finer than one cell, so there is nothing to do."""
    cats = checkerboard()
    assert generalize(cats, 1.0) is cats
    assert generalize(cats, 0.0) is cats


def test_generalize_is_a_no_op_on_a_single_colour():
    cats = np.full((20, 20), "forest", dtype="<U8")
    assert generalize(cats, 8.0) is cats


def test_generalize_dissolves_a_speck_into_its_surroundings():
    cats = np.full((40, 40), "forest", dtype="<U8")
    cats[20, 20] = "water"                       # one cell: unprintable
    out = generalize(cats, 6.0)
    assert (out == "forest").all()


def test_generalize_keeps_a_feature_bigger_than_the_floor():
    cats = np.full((40, 40), "forest", dtype="<U8")
    cats[10:30, 10:30] = "water"
    out = generalize(cats, 6.0)
    assert (out[15:25, 15:25] == "water").all()
    assert (out[:5, :5] == "forest").all()


def test_generalize_leaves_a_straight_border_straight():
    """Blurring a straight edge does not move it — a reclaimed coastline or an
    urban parcel edge has to come back exactly where it was."""
    cats = np.full((40, 40), "forest", dtype="<U8")
    cats[:, :20] = "water"
    out = generalize(cats, 6.0)
    assert (out == cats).all()


def test_generalize_never_invents_a_colour():
    out = generalize(checkerboard(), 9.0)
    assert set(np.unique(out)) <= {"water", "forest"}
    assert out.shape == (40, 40)
    assert out.dtype == checkerboard().dtype


def test_generalize_is_deterministic():
    cats = checkerboard()
    assert (generalize(cats, 5.0) == generalize(cats, 5.0)).all()


# ---- the composed grid -----------------------------------------------------

def square_grid(n=8):
    """A grid over SQUARE, so a parcel parsed from MEMBER covers all of it."""
    return ElevationGrid(elev=np.zeros((n, n)),
                         lons=np.linspace(139.0, 139.1, n),
                         lats=np.linspace(35.0, 35.1, n))


def test_a_grid_too_small_to_paint_is_skipped(make_grid_fn=None):
    """Guarded before anything is fetched, so this stays offline."""
    tiny = ElevationGrid(elev=np.zeros((1, 1)), lons=np.array([139.0]),
                         lats=np.array([35.0]))
    assert category_grid(tiny) is None


# ---- weak classes ----------------------------------------------------------

def test_a_weak_class_paints_a_sentinel_rather_than_its_category():
    """`category_grid` has to tell a weak cell from a firm one, so `_paint`
    marks it instead of resolving it."""
    rings = parse(MEMBER.format(code=214, outer=ring(SQUARE), holes=""))
    with patch.object(coloring, "_load_rings", return_value=rings), \
         patch.object(coloring, "process_map", return_value=[True]):
        painted, all_loaded = coloring._paint(square_grid(), [("533900", "u")])
    assert all_loaded
    assert (painted == _WEAK_IDX[214]).any()
    assert not (painted == _IDX[WEAK_CLASSES[214]]).any()


def paint_as(painted, classes):
    with patch.object(coloring, "_plateau_index_grid", return_value=painted), \
         patch.object(coloring.jaxa, "class_grid", return_value=classes):
        return category_grid(square_grid())


def test_a_weak_cell_takes_the_reading_a_firm_one_would_not():
    """214 公益施設用地 is one parcel for 皇居 and one for a city hall; only
    the fallback can say which of them has a forest on it."""
    painted = np.full((8, 8), _IDX["urban"], np.uint8)
    painted[:, :4] = _WEAK_IDX[214]
    out = paint_as(painted, np.full((8, 8), 8, np.uint8))  # 8 = 常緑広葉
    assert (out[:, :4] == "forest").all()
    assert (out[:, 4:] == "urban").all()


@pytest.mark.parametrize("classes", [None, np.zeros((8, 8), np.uint8)],
                         ids=["no tile at all", "tile with no data"])
def test_a_weak_cell_keeps_its_luse_class_where_jaxa_is_silent(classes):
    """Deferring is not discarding: with nothing to defer to, the sentinel has
    to resolve back to the category the code maps to — never leak, never fall
    through to the plain terrain colour."""
    out = paint_as(np.full((8, 8), _WEAK_IDX[214], np.uint8), classes)
    assert (out == WEAK_CLASSES[214]).all()


# ---- lava ------------------------------------------------------------------

def paint_on_lava(painted, classes, west_half=True):
    """`category_grid` with volcanic rock mapped under the grid's west half."""
    def rock(lons, lats):
        return lons < square_grid().lons[4] if west_half else np.zeros(lons.shape, bool)
    with patch.object(coloring.geology, "volcanic_rock", side_effect=rock) as asked:
        return paint_as(painted, classes), asked


@pytest.mark.parametrize("cls", [10, 15], ids=["bare", "rock shore"])
def test_bare_ground_on_volcanic_rock_is_lava_and_elsewhere_stays_bare(cls):
    """裏砂漠 and a sand beach are the same land-cover class."""
    out, _ = paint_on_lava(np.full((8, 8), _IDX["bare"], np.uint8),
                             np.full((8, 8), cls, np.uint8))
    assert (out[:, :4] == "lava").all()
    assert (out[:, 4:] == "bare").all()


def test_lava_is_found_where_only_jaxa_covers_the_ground():
    out, _ = paint_on_lava(None, np.full((8, 8), 10, np.uint8))
    assert (out[:, :4] == "lava").all()


@pytest.mark.parametrize("cls", [5, 6, jaxa.SOLAR_PANEL, 0],
                         ids=["grass", "forest", "solar panels", "no data"])
def test_a_bare_parcel_jaxa_does_not_see_as_bare_rock_is_not_lava(cls):
    """PLATEAU draws 大島's whole caldera as one 205 parcel, grass and all."""
    out, asked = paint_on_lava(np.full((8, 8), _IDX["bare"], np.uint8),
                                 np.full((8, 8), cls, np.uint8))
    assert (out == "bare").all()
    assert not asked.called


def test_land_use_other_than_bare_ground_is_never_lava():
    """A town on a lava flow is a town, whatever JAXA makes of its car parks."""
    out, asked = paint_on_lava(np.full((8, 8), _IDX["urban"], np.uint8),
                                 np.full((8, 8), 10, np.uint8))
    assert (out == "urban").all()
    assert not asked.called


# ---- the geological map ----------------------------------------------------

def rock_tile(colour, alpha=255):
    img = Image.new("RGBA", (256, 256), (*colour.to_bytes(3, "big"), alpha))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def rock_at(tmp_path, *responses, lons=(139.41,), lats=(34.72,)):
    replies = [r if isinstance(r, Exception) else
               SimpleNamespace(content=r, raise_for_status=lambda: None) for r in responses]
    with patch.object(geology, "DATA_DIR", tmp_path), \
         patch.object(geology, "session") as session:
        session().get.side_effect = replies
        return geology.volcanic_rock(np.array(lons), np.array(lats)), session().get


@pytest.mark.parametrize("tile,expected", [
    (rock_tile(0x70658F), True),      # H_vbs_al 完新世 玄武岩
    (rock_tile(0xCB4800), True),      # H_vis_al 完新世 安山岩
    (rock_tile(0xFFBFE1), False),     # Q33_vas_ap 大規模火砕流 (シラス台地)
    (rock_tile(0x70658F, 0), False),  # transparent: the sea, or off the map
], ids=["basalt", "andesite", "ignimbrite plain", "no map"])
def test_a_tile_colour_names_its_rock(tmp_path, tile, expected):
    got, _ = rock_at(tmp_path, tile)
    assert got.tolist() == [expected]


def test_a_geology_tile_is_fetched_once(tmp_path):
    _, get = rock_at(tmp_path, rock_tile(0x70658F), lons=(139.41, 139.411), lats=(34.72, 34.72))
    assert get.call_count == 1
    got, get = rock_at(tmp_path)          # from the cache; a request would raise
    assert got.tolist() == [True] and get.call_count == 0


def test_the_geological_map_being_down_leaves_the_ground_as_it_was(tmp_path):
    """One failure is enough: waiting out a timeout per tile would not be."""
    with patch.object(geology, "thread_map", lambda fn, jobs, _: [fn(*j) for j in jobs]):
        got, get = rock_at(tmp_path, requests.ConnectionError(),
                             lons=(139.4, 139.5, 139.6), lats=(34.7, 34.7, 34.7))
    assert not got.any()
    assert get.call_count == 1


def test_every_weak_class_is_a_class_that_exists():
    assert set(WEAK_CLASSES) <= set(LUSE_CATEGORY)
    assert set(WEAK_CLASSES.values()) <= set(_PALETTE)
    # Sentinels have to sit above the palette, inside `_paint`'s 8-bit canvas.
    assert all(len(_PALETTE) <= s < 256 for s in _WEAK_IDX.values())
