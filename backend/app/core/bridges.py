"""PLATEAU brid (bridges/elevated structures) -> printable solids in the scene.

Source: PLATEAU CityGML `brid` files (one per 3rd-level mesh, 8-digit code),
resolved from a bbox via the same data-catalog API used for buildings. A mesh
can appear under several municipalities — sometimes partitioned (each city
carries only its own bridges), sometimes the identical mesh-wide file
duplicated into every city's dataset (2025 pref sets). We load *all* of them
per mesh and render each distinct content once.

Unlike buildings — which sit *on* the terrain and get their own vertical
exaggeration — a bridge spans a river/valley at a fixed elevation, so it must
track the terrain's vertical transform: its CityGML heights (標高 T.P., same
datum as the GSI DEM) are projected through `Projection.z_of`, placing the deck
at its true height above the (exaggerated) relief, rising and falling with
`vertical_scale` exactly as the surrounding terrain does.

For printing, the raw deck/girder geometry is far below the FDM nozzle and a
deck floating in mid-air cannot be printed at all. So a bridge is never printed
as-is, and what it becomes depends on the scale (`massing.keeps_its_shape`).

Zoomed in, the towers, cables and piers are all wider than the nozzle and the
structure keeps its own shape, thickened until nothing is finer than
`min_feature_mm` (voxel.py). Piers in the data are what it stands on; where
PLATEAU modelled a deck with nothing under it, props are dropped to the terrain
at `PILLAR_SPACING_MM`, because nothing floating can be printed.

Zoomed out, none of that survives a printed line tens of metres wide, so each
connected span is reduced to its footprint and rebuilt as a thick deck slab at
the real deck elevation plus stout pillars to the terrain (massing.py). Short
spans become a single solid block to the ground.

Reading and triangulating a CityGML file is `citygml.py`'s job, the same as for
buildings; only the feature namespace and the placement differ here. Triangulated
polygons are cached per mesh as a compact npz in geographic coordinates so the
heavy parse runs once.
"""
from __future__ import annotations

from . import cache as disk_cache, report

import hashlib

import numpy as np
import requests
import shapely
import trimesh
from lxml import etree
from shapely.geometry import box

from . import citygml, plateau
from .export import Body
from .net import atomic_savez
from .massing import footprint_of, geoms, keeps_its_shape, printable, prism
from .voxel import solid_from
from .mesh import Projection

EMBED_MM = 0.5            # how far a pillar/block base sinks into the terrain
DECK_THICKNESS_MM = 1.2  # printable deck-slab thickness (raised to min_feature)
PILLAR_SPACING_MM = 8.0  # target gap between support pillars along a long span

_BRID_NS = "http://www.opengis.net/citygml/bridge/2.0"
_BRIDGE_TAG = f"{{{_BRID_NS}}}Bridge"
# LOD1 geometry containers (a coarse prism). Used only when a feature carries no
# finer LOD2/LOD3 surfaces, so we never render a bridge twice.
_LOD1_TAGS = (
    f"{{{_BRID_NS}}}lod1Solid",
    f"{{{_BRID_NS}}}lod1Geometry",
    f"{{{_BRID_NS}}}lod1MultiSurface",
)


def _has_inline_ring(poly: etree._Element) -> bool:
    """True if a gml:Polygon has its own exterior ring (not an xlink reference)."""
    return poly.find("gml:exterior/gml:LinearRing/gml:posList",
                     {"gml": citygml.GML_NS}) is not None


def _bridge_polygons(bridge: etree._Element):
    """Yield (exterior, holes) for one Bridge feature, preferring its finest LOD.

    Every real surface in PLATEAU brid is an inline gml:Polygon; the lodNSolid
    composites them by xlink (contributing no inline geometry), so iterating
    inline polygons yields each exactly once. If a feature carries both a coarse
    lod1Solid and finer surfaces, the lod1 polygons are dropped so it is not
    rendered twice.
    """
    inline = [p for p in bridge.iter(citygml.POLYGON_TAG) if _has_inline_ring(p)]
    if not inline:
        return
    lod1_ids = {
        id(p)
        for tag in _LOD1_TAGS
        for container in bridge.iter(tag)
        for p in container.iter(citygml.POLYGON_TAG)
    }
    finer = [p for p in inline if id(p) not in lod1_ids]
    for poly in (finer or inline):
        yield citygml.rings(poly)


def _cache_path(mesh: str, url: str):
    return plateau.cache_file("bridges", mesh, url)


def _geometry(mesh: str, url: str):
    """Cached geographic geometry for one brid GML.

    Returns (verts (N,3) lon/lat/h, faces (M,3)) or None on failure.
    Module-level so `plateau.distinct_files` can hand it to a parse worker
    by reference.
    """
    cache = _cache_path(mesh, url)
    if (d := disk_cache.load_npz(cache)) is not None:
        return d["verts"], d["faces"]

    lat_mid = citygml.mesh_lat_mid(mesh)
    all_v, all_f = [], []
    voff = 0
    try:
        for b in citygml.stream_features(url, _BRIDGE_TAG):
            for ext, holes in _bridge_polygons(b):
                if len(ext) < 3:
                    continue
                tri = citygml.triangulate(ext, holes, lat_mid)
                if tri is None:
                    continue
                pts, faces = tri
                all_v.append(pts)
                all_f.append(faces + voff)
                voff += len(pts)
    except (requests.RequestException, OSError, ValueError, etree.LxmlError):
        report.warn("bridges")
        return None

    if not all_v:
        verts = np.empty((0, 3), np.float32)
        faces = np.empty((0, 3), np.int32)
    else:
        verts = np.vstack(all_v).astype(np.float32)
        faces = np.vstack(all_f).astype(np.int32)
    atomic_savez(cache, verts=verts, faces=faces)
    return verts, faces


def _content_key(geo) -> bytes | None:
    """What makes one file's bridges distinct, or None when it has none.

    Same-mesh files from different cities may be byte-identical duplicates
    (2025 pref sets): render each content once.
    """
    verts, faces = geo
    if len(verts) == 0:
        return None
    return hashlib.sha1(verts.tobytes() + faces.tobytes()).digest()


class PlateauBridgeProvider:
    """PLATEAU brid (bridge) provider. Covers PLATEAU cities only."""

    def bridge_body(
        self,
        proj: Projection,
        min_feature_mm: float = 0.8,
        clip: shapely.Polygon | None = None,
    ) -> Body | None:
        """One Body of every covered bridge, massed as deck slabs + ground pillars.

        Each connected span is reduced to a footprint, capped with a thick deck
        slab at the real deck elevation (so it tracks `vertical_scale`), and tied
        to the ground with stout pillars so nothing floats. `min_feature_mm` sets
        the minimum printable width. `clip` (print mm) replaces the grid rectangle
        as the print outline when the model is a rotated rect / hexagon.
        """
        urls = plateau.file_urls("brid", plateau.mesh3_codes(proj.grid.bbox))
        if not urls:
            report.warn("bridges", "no_coverage")
            return None

        verts, faces = [], []
        voff = 0
        for v, f in plateau.distinct_files(
            urls, cache_path=_cache_path, load=_geometry, key=_content_key
        ):
            verts.append(v)
            faces.append(f + voff)
            voff += len(v)
        if not verts:
            return None

        verts = np.vstack(verts)
        faces = np.vstack(faces)
        lon, lat, h = verts[:, 0], verts[:, 1], verts[:, 2]
        xy = np.column_stack([proj.x_of(lon), proj.y_of(lat)])  # print mm
        z_real = proj.z_of(h)  # deck elevation in mm (tracks vertical_scale)

        # The print outline, in the same mm frame as the footprints: the model's
        # own (rotated rect / hexagon) or, by default, the fetched grid rectangle.
        if clip is None:
            clip = proj.grid_box()
        shapely.prepare(clip)

        # Clip to the print footprint by face centroid, so a bridge crossing the
        # boundary keeps its inside portion instead of vanishing whole. A deck
        # triangle spans tens of metres, so this only decides which faces feed
        # the footprint — `printable` below cuts it flush with the outline.
        faces = faces[shapely.contains_xy(
            clip, xy[faces, 0].mean(axis=1), xy[faces, 1].mean(axis=1)
        )]
        if len(faces) == 0:
            return None

        # Zoomed in far enough that the structure still has a shape of its own,
        # it is kept and thickened rather than reduced to a deck slab (see
        # massing.keeps_its_shape): the towers, the cables and the piers are all
        # wider than the nozzle there, and a suspension bridge reduced to its
        # footprint is a plate on stilts at the wrong height.
        if keeps_its_shape(proj, min_feature_mm):
            xyz = np.column_stack([xy[:, 0], xy[:, 1], z_real])
            shaped = solid_from(xyz, faces, min_feature_mm, proj=proj,
                                embed=EMBED_MM, spacing=PILLAR_SPACING_MM,
                                outline=clip)
            # Bridges share the "building" colour layer (one structure category).
            return None if shaped is None else Body(shaped, "building")

        # One footprint polygon per connected span; mass each into deck + pillars.
        fp_all = footprint_of(xy, faces)
        if fp_all is None:
            return None
        pieces: list[trimesh.Trimesh] = []
        for span in geoms(fp_all):
            sp = printable(span, min_feature_mm, clip)
            if sp is None:
                continue
            for poly in geoms(sp):
                pieces.extend(_span_pieces(poly, xy, z_real, proj, min_feature_mm))
        if not pieces:
            return None

        # Keep the deck slab and pillars as separate watertight shells (they
        # overlap; a slicer unions them). Welding them here would create
        # non-manifold edges where a pillar meets the deck, so no merge.
        mesh = pieces[0] if len(pieces) == 1 else trimesh.util.concatenate(pieces)
        # Bridges share the "building" colour layer (one structure category in UI).
        return Body(mesh, "building")


def _span_pieces(fp, xy, z_real, proj, min_feature) -> list[trimesh.Trimesh]:
    """Mass one span footprint into a deck slab plus supports reaching the terrain.

    The deck top is a high percentile of the bridge's real elevations under the
    span (robust to stray-high verts like railings/cables); the slab is thick
    enough to print. Short spans get a single solid block to the ground; long
    spans get periodic pillars plus guaranteed abutments at the two far ends, so
    the deck is always tied down and nothing floats.
    """
    deck_th = max(DECK_THICKNESS_MM, min_feature)
    probe = fp.buffer(min_feature)                       # verts may sit on the rim
    # Every bridge vert in the model is tested against every span: index the
    # span's outline, and test only the verts inside its box.
    shapely.prepare(probe)
    x0, y0, x1, y1 = probe.bounds
    near = np.flatnonzero((xy[:, 0] >= x0) & (xy[:, 0] <= x1)
                          & (xy[:, 1] >= y0) & (xy[:, 1] <= y1))
    pm = np.zeros(len(xy), bool)
    pm[near] = shapely.contains_xy(probe, xy[near, 0], xy[near, 1])
    if not pm.any():
        return []
    deck_top = float(np.percentile(z_real[pm], 90.0))
    deck_bot = deck_top - deck_th

    pieces: list[trimesh.Trimesh] = []
    deck = prism(fp, deck_bot, deck_top)
    if deck is not None:
        pieces.append(deck)

    ext = np.asarray(fp.exterior.coords)[:-1, :2]
    if len(ext) < 2:
        return pieces
    step = max(1, len(ext) // 24)                        # terrain probe around outline
    probe_xy = ext[::step]
    terr = proj.sample_z(proj.lon_of(probe_xy[:, 0]), proj.lat_of(probe_xy[:, 1]))

    minx, miny, maxx, maxy = fp.bounds
    span_len = float(np.hypot(maxx - minx, maxy - miny))
    if span_len < 2.0 * PILLAR_SPACING_MM:
        # Short span: one solid block from the lowest ground up to the deck.
        block = prism(fp, float(np.min(terr)) - EMBED_MM, deck_top)
        if block is not None:
            pieces.append(block)
        return pieces

    # Long span: periodic pillars + abutments at the two far ends.
    s = max(0.75, 0.75 * min_feature)                    # pillar half-width
    inner = fp.buffer(-0.5 * min_feature)
    if inner.is_empty:
        inner = fp
    centers = _pillar_centers(fp, inner) + _span_ends(ext)
    for cx, cy in centers:
        terrain_z = float(proj.sample_z(proj.lon_of(cx), proj.lat_of(cy)))
        if terrain_z >= deck_bot - 0.1:                  # deck already meets the ground
            continue
        cell = box(cx - s, cy - s, cx + s, cy + s).intersection(fp)
        if cell.is_empty or cell.area < (0.4 * min_feature) ** 2:
            continue
        leg = prism(cell, terrain_z - EMBED_MM, deck_bot)
        if leg is not None:
            pieces.append(leg)
    return pieces


def _pillar_centers(fp, inner) -> list[tuple[float, float]]:
    """Grid points inside `inner` at ~PILLAR_SPACING apart (support placements)."""
    minx, miny, maxx, maxy = fp.bounds
    xs = np.arange(minx + PILLAR_SPACING_MM / 2, maxx, PILLAR_SPACING_MM)
    ys = np.arange(miny + PILLAR_SPACING_MM / 2, maxy, PILLAR_SPACING_MM)
    if xs.size == 0 or ys.size == 0:
        return []
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    m = shapely.contains_xy(inner, pts[:, 0], pts[:, 1])
    return [(float(x), float(y)) for x, y in pts[m]]


def _span_ends(ext: np.ndarray) -> list[tuple[float, float]]:
    """The two farthest-apart outline points (the span's abutments)."""
    c = ext - ext.mean(axis=0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    t = c @ vt[0]                                        # project onto principal axis
    return [tuple(ext[int(t.argmin())]), tuple(ext[int(t.argmax())])]
