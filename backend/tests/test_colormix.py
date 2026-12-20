"""Colour mixing: which filaments a colour is printed with, and the 3MF that
tells PrusaSlicer so.

What PrusaSlicer makes of the file was checked by slicing real models with
2.9.6; what is pinned here is everything it was found to depend on.
"""
from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest
import trimesh

from app.core.colormix import (
    FIRST_VIRTUAL_ID, MAX_FILAMENTS, MixPlan, Recipe, mix_colors,
    parse_filaments, plan_mix,
)
from app.core.export import DEFAULT_COLORS, Body, _paint_code, export_bodies

_3MF = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
_PAINT = "{http://schemas.slic3r.org/3mf/2017/06}mmu_segmentation"

BLUE, YELLOW, RED, GREEN = "#1f5fa8", "#f2c230", "#d8352a", "#3f7d3a"


def ramp(label: str, rise: float) -> Body:
    """A wedge 10 x 10 whose top climbs `rise` per unit run."""
    z = 10.0 * rise
    points = [(x, y, h) for x, h in ((0, 0), (10, 0), (0, 1), (10, 1 + z))
              for y in (0, 10)]
    return Body(trimesh.convex.convex_hull(np.array(points, float)), label)


# ---- input -----------------------------------------------------------------

def test_filaments_are_read_in_slot_order():
    assert parse_filaments(" #FF0000, #00ff00 ") == ("#ff0000", "#00ff00")
    assert parse_filaments("") == ()


@pytest.mark.parametrize("value", [
    "#ff0000", "red,blue", "#ff0000,#00ff0", "#ff0000,,#00ff00",
    ",".join(["#ff0000"] * (MAX_FILAMENTS + 1)),
])
def test_unusable_filaments_are_refused(value):
    with pytest.raises(ValueError, match="フィラメント"):
        parse_filaments(value)


# ---- the prediction --------------------------------------------------------

@pytest.mark.parametrize("parts, expected", [
    # Printed by Prusa's own prusa_fdm_mixer (PrusaSlicer 2.9.6).
    (((BLUE, 0.5), (YELLOW, 0.5)), "#6e7b5a"),
    ((("#0a6fb5", 0.5), ("#f6d021", 0.5)), "#628a55"),
])
def test_blends_match_prusas_model(parts, expected):
    assert mix_colors(parts) == expected


def test_a_pure_filament_keeps_its_own_colour():
    assert mix_colors(((BLUE, 1.0), (YELLOW, 0.0))) == BLUE


# ---- the plan --------------------------------------------------------------

def test_a_colour_no_filament_has_is_blended_on_a_slope():
    plan = plan_mix([ramp("forest", 1.0)], DEFAULT_COLORS, (BLUE, YELLOW, RED))
    assert plan.recipes["forest"] == Recipe(((1, 1), (2, 1)))
    assert plan.colors["forest"] == mix_colors(((BLUE, 0.5), (YELLOW, 0.5)))


def test_level_ground_is_never_blended():
    """One layer is one filament: a blend there would print as whichever of
    its filaments came out on top."""
    plan = plan_mix([ramp("forest", 0.0)], DEFAULT_COLORS, (BLUE, YELLOW, RED))
    assert not plan.recipes["forest"].is_blend


def test_a_filament_that_already_fits_is_not_blended_away():
    plan = plan_mix([ramp("forest", 1.0)], DEFAULT_COLORS, (BLUE, YELLOW, GREEN))
    assert plan.recipes["forest"] == Recipe(((3, 1),))
    assert plan.colors["forest"] == GREEN


def test_a_colour_seen_only_from_the_side_still_gets_a_filament():
    wall = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [0, 0, 1]], [[0, 1, 2]],
                           process=False)
    plan = plan_mix([Body(wall, "track")], DEFAULT_COLORS, (BLUE, RED))
    assert plan.recipes["track"] == Recipe(((2, 1),))


def test_labels_with_the_same_recipe_share_a_virtual_extruder():
    green = Recipe(((1, 1), (2, 1)))
    plan = MixPlan((BLUE, YELLOW), {"forest": green, "track": Recipe(((2, 1),)),
                                    "wetland": green}, {})
    assert plan.extruder_of("forest") == plan.extruder_of("wetland") == FIRST_VIRTUAL_ID
    assert plan.extruder_of("track") == 2
    assert len(json.loads(plan.to_json())["virtual_extruders"]) == 1


# ---- the 3MF ---------------------------------------------------------------

@pytest.fixture
def mixed_3mf():
    """A blended slope, a plain track, and a two-colour nameplate."""
    plaque = trimesh.creation.box((4, 4, 1))
    labels = np.where(plaque.face_normals[:, 2] > 0.5, "label", "plate").astype("<U8")
    bodies = [ramp("forest", 1.0), ramp("track", 0.0), Body(plaque, labels)]
    plan = plan_mix(bodies, DEFAULT_COLORS, (BLUE, YELLOW, RED, "#2b2b2b"))
    data, _, _ = export_bodies(bodies, "3mf", plan.colors, "出典", mix=plan)
    return bodies, plan, zipfile.ZipFile(io.BytesIO(data))


def test_the_bodies_become_parts_of_one_object(mixed_3mf):
    """As separate objects PrusaSlicer would print them through each other."""
    bodies, plan, z = mixed_3mf
    root = ET.fromstring(z.read("3D/3dmodel.model"))
    assert len(root.findall(".//m:object", _3MF)) == 1
    assert len(root.findall(".//m:build/m:item", _3MF)) == 1
    tris = root.findall(".//m:triangle", _3MF)
    verts = root.findall(".//m:vertex", _3MF)

    volumes = ET.fromstring(z.read("Metadata/Slic3r_PE_model.config")).findall(".//volume")
    read = [{m.get("key"): m.get("value") for m in v.findall("metadata")} for v in volumes]
    assert [r["name"] for r in read] == ["forest", "track", "nameplate"]
    assert read[0]["extruder"] == str(FIRST_VIRTUAL_ID)
    assert read[1]["extruder"] == "3"

    # Each part gets back exactly its own triangles.
    for volume, body in zip(volumes, bodies):
        span = tris[int(volume.get("firstid")):int(volume.get("lastid")) + 1]
        got = np.array([[[float(verts[int(t.get(v))].get(a)) for a in "xyz"]
                         for v in ("v1", "v2", "v3")] for t in span])
        np.testing.assert_allclose(got, body.mesh.triangles, atol=1e-5)


def test_the_second_colour_of_a_part_is_painted_on(mixed_3mf):
    bodies, plan, z = mixed_3mf
    tris = ET.fromstring(z.read("3D/3dmodel.model")).findall(".//m:triangle", _3MF)
    codes = [t.get(_PAINT) for t in tris]
    plaque = bodies[2]
    ours = codes[-len(plaque.mesh.faces):]
    assert not any(codes[:-len(plaque.mesh.faces)])
    assert plan.extruder_of("label") != plan.extruder_of("plate")
    own = plaque.labels[0]
    for code, label in zip(ours, plaque.labels):
        assert code == (None if label == own else _paint_code(plan.extruder_of(str(label))))


def test_the_recipe_file_is_the_one_prusaslicer_reads(mixed_3mf):
    _, _, z = mixed_3mf
    recipe = json.loads(z.read("Metadata/Prusa_Slicer_full_spectrum.json"))
    assert recipe["version"] == 1
    assert [p["color"] for p in recipe["physical_extruders"]] == [
        BLUE, YELLOW, RED, "#2b2b2b"]
    assert recipe["virtual_extruders"] == [{
        "id": FIRST_VIRTUAL_ID, "kind": "fullspectrum", "color": "#6e7b5a",
        "components": [{"extruder": 1, "ratio": 0.5}, {"extruder": 2, "ratio": 0.5}],
    }]


def test_the_package_opens_as_a_project_without_settings_of_its_own(mixed_3mf):
    """No config file and PrusaSlicer imports bare geometry, dropping the
    recipes; a config with anything in it would replace the user's presets."""
    _, _, z = mixed_3mf
    assert z.read("Metadata/Slic3r_PE.config") == b""


def test_virtual_extruders_stay_clear_of_the_printers_own():
    """On a collision PrusaSlicer renumbers painted faces but not parts."""
    assert FIRST_VIRTUAL_ID > MAX_FILAMENTS


def test_without_mixing_the_file_carries_no_assignment():
    data, _, _ = export_bodies([ramp("forest", 1.0)], "3mf")
    z = zipfile.ZipFile(io.BytesIO(data))
    assert not {"Metadata/Slic3r_PE.config",
                "Metadata/Prusa_Slicer_full_spectrum.json"} & set(z.namelist())
    assert b"extruder" not in z.read("Metadata/Slic3r_PE_model.config")


@pytest.mark.parametrize("extruder, code", [
    (1, "4"), (2, "8"), (3, "0C"), (9, "6C"), (16, "DC"), (17, "00EC"), (30, "0DEC"),
])
def test_paint_codes_follow_prusaslicers_bitstream(extruder, code):
    assert _paint_code(extruder) == code
