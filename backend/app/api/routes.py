"""API routes."""
from __future__ import annotations

from typing import NamedTuple
import inspect
import os

import requests

import trimesh
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, Request
from fastapi.responses import Response, JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from .. import jobs
from ..core import report
from shapely.geometry import box
from shapely.ops import transform

from ..config import MAX_GPX_BYTES, MAX_SVG_BYTES
from ..core.bridges import PlateauBridgeProvider
from ..core.buildings import PlateauBuildingProvider
from ..core.colormix import MixPlan, parse_filaments, plan_mix
from ..core.export import DEFAULT_COLORS, Body
from ..core.gpx import (
    clip_track, expand_bbox, parse_bbox_param, parse_gpx,
    parse_time_range_param, trim_track,
)
from ..core.coloring import category_grid, generalize
from ..core.mesh import MeshParams, make_projection, terrain_solid
from ..core.nameplate import (
    Levels, clamp_side, inset_ink, inset_plate_outline, nameplate_bodies,
    plate_base, plate_ink, plate_levels, plate_to_print, to_plate_frame,
)
from ..core.region import (
    Region, clip_track_to_polygon, parse_lonlat_param, parse_rotation_param,
    parse_shape_param,
)
from ..core.roads import PlateauRoadProvider
from ..core.stamp import ascii_credit, engrave_credit, formal_credit
from ..core.terrain import MAX_ZOOM, MIN_ZOOM, fetch_elevation_grid
from ..core.track import track_ridge

router = APIRouter(prefix="/api")


@router.get("/health")
def health() -> dict:
    if not jobs.manager.healthy():
        raise HTTPException(503, "generation supervisor unavailable")
    return {"status": "ok"}


def _read_upload(upload: UploadFile, limit: int, what: str) -> bytes:
    """An upload's bytes, refusing anything past `limit`.

    Reads one byte past the ceiling rather than trusting a declared size, so
    what is measured is what actually arrived. The body as a whole is already
    capped before it is parsed (`limits.LimitRequestBody`); this is what tells
    a caller *which* of their files was the problem.
    """
    data = upload.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"{what}が大きすぎます（上限 {limit // (1024 * 1024)} MB）",
        )
    return data


class PlatePlan(NamedTuple):
    """A 銘板 worked out ahead of the terrain it is let into."""
    ink: object       # artwork, plate frame
    tile: object      # the plate under it, plate frame
    at: tuple         # (x, y, deg) placing the plate frame in the print frame
    levels: Levels    # the z planes it occupies
    footprint: object # the tile in lon/lat — where the map gets routed out


def _plate_plan(
    svg: bytes, center: str, width_mm: float, depth_mm: float, rotation_deg: float,
    relief_mm: float, base_thickness_mm: float, region: Region, proj,
) -> PlatePlan | None:
    """Resolve the nameplate's geometry and the pocket it needs in the map.

    Runs before anything is built: the plaque is a plate let into the model,
    so the terrain has to know about it. The plate frame is the one thing that
    stays axis-aligned — the model outline is brought into it, and only the
    footprint goes back out (through the region's rotation) to reach the DEM.
    """
    if not svg.strip():
        return None
    if not center:
        raise ValueError("銘板の位置が指定されていません")
    plon, plat = parse_lonlat_param(center)
    cx, cy = region.print_xy(float(proj.x_of(plon)), float(proj.y_of(plat)), proj)
    at = (float(cx), float(cy), parse_rotation_param(rotation_deg))

    # The plain-rect path never rotates, so its model is the fetched grid
    # itself (which can snap a hair wider than the requested bbox).
    outline_mm = (proj.grid_box() if region.is_plain
                  else region.outline_print_mm(proj))
    model = to_plate_frame(outline_mm.buffer(-0.2), at)
    ink = plate_ink(svg, inset_plate_outline(
        clamp_side(width_mm), clamp_side(depth_mm), model
    ))
    tile = plate_base(ink, model)   # the tile is the ink's box, so trim after
    ink = inset_ink(ink, tile)

    def to_lonlat(x, y):
        mx, my = region.map_xy(x, y, proj)
        return proj.lon_of(mx), proj.lat_of(my)

    footprint = transform(to_lonlat, plate_to_print(tile, at))
    z_lo, _ = proj.z_range_under(footprint)
    levels = plate_levels(
        z_lo, relief_mm,
        # The tile has to stay inside the base — a plaque poking out of the
        # underside would hold the print off the bed. Leave a little material
        # under it too, but only out of a base thick enough to spare it.
        z_floor=min(0.4, max(0.0, base_thickness_mm - 0.6)) - base_thickness_mm,
    )
    return PlatePlan(ink, tile, at, levels, footprint)


# Metres of ground under one printed millimetre, past which PLATEAU's structure
# layer has nothing left to say. Every building, block and arterial is by then
# far below the finest line the printer can draw, so what would come back is a
# featureless lump over each city — and asking is also the point at which it
# becomes rude, since the catalog is queried thirty 1 km meshes at a time and a
# flight track's extent runs to tens of thousands of requests for geometry that
# could not have been printed. Land-use colouring is not gated with it: those
# files are 10 km meshes, a hundredth of the traffic, and sea against forest
# against city still reads at any scale.
STRUCTURE_LIMIT_M_PER_MM = 600.0


def _structures_can_show(proj) -> bool:
    """Whether PLATEAU buildings/bridges/roads could print at this scale."""
    return 1.0 / proj.scale <= STRUCTURE_LIMIT_M_PER_MM


def _structure_clip(clip_mm, plate: PlatePlan | None, proj):
    """The outline buildings and bridges are cut to, minus the 銘板.

    Nothing stands on the plaque. The map under it has just been routed out
    for the plate, so a block or a bridge deck left there would rise out of
    the pocket and bury the artwork — and the plate is the one thing on the
    model the reader has to be able to read. A user can place the plate clear
    of their own track; they cannot place it clear of the city, so it is the
    structures that give way. What straddles the edge is cut flush with it,
    the same as at the model's own outline.
    """
    if plate is None:
        return clip_mm
    if clip_mm is None:            # plain rect: the fetched grid is the outline
        clip_mm = proj.grid_box()
    return clip_mm.difference(
        transform(lambda x, y: (proj.x_of(x), proj.y_of(y)), plate.footprint)
    )


def _building_clip(structure_clip, roads, proj):
    """The structure outline with the road grooves taken out of it as well.

    Buildings only: a bridge deck *is* a road, so cutting it along the road it
    carries would take the span apart. The terrain is left alone too — the map
    keeps its real surface and only the massing is divided.
    """
    if roads is None or roads.is_empty:
        return structure_clip
    if structure_clip is None:
        structure_clip = proj.grid_box()
    return structure_clip.difference(roads)


def _terrain_bodies(proj, min_color_mm: float, clip_mm) -> tuple[list[Body], bool]:
    """The terrain as one solid per colour, and whether land use was painted.

    PLATEAU luse is painted as it stands; JAXA HRLULC fills the cells PLATEAU
    doesn't classify and the ones where it names an owner rather than a
    surface; the rest stays the terrain colour. Neither source covering the
    area means plain terrain-coloured ground — and the credit must then not
    name land-use sources the model never used, which is what the flag is for.
    """
    cat_grid = category_grid(proj.grid)
    landuse = cat_grid is not None
    smooth_colors = False
    if landuse and min_color_mm > 0:
        # Colour detail is set in print mm, independently of the terrain's:
        # one DEM cell is a fraction of a mm, far under what a multi-material
        # printer resolves, so anything finer than `min_color_mm` is
        # dissolved before the mesh is cut.
        grid = proj.grid
        cell_mm = min(
            float(proj.x_of(grid.lons[1]) - proj.x_of(grid.lons[0])),
            float(proj.y_of(grid.lats[1]) - proj.y_of(grid.lats[0])),
        )
        if cell_mm > 0:
            cat_grid = generalize(cat_grid, min_color_mm / cell_mm)
            smooth_colors = True
    # Generalised colours get the contour cut too: dissolving fine features
    # is only half the job, the borders still have to leave the grid (cells
    # cut along a marching-squares polyline, then straightened) or the
    # colours read as a mosaic of squares. Painting as-is (the slider at 0)
    # keeps the raw cell edges, detail and all.
    return terrain_solid(proj, cat_grid, naturalize=smooth_colors, clip=clip_mm), landuse


def _structure_bodies(
    proj, building_scale: float, min_feature_mm: float, clip_mm, structure_clip,
) -> list[Body]:
    """The PLATEAU structure layer: buildings and bridges, split by the arterials.

    Bridges/elevated structures share the buildings toggle and colour layer;
    both take the same fork on scale (massing.keeps_its_shape) and differ only
    in placement: buildings are snapped onto the terrain surface, bridges keep
    their real deck elevation and are tied down to it.

    大通りで街区を割る. Below ~1:40,000 no real road is a nozzle wide, so the
    arterials are cut in deliberately rather than waited for (roads.py).
    Nothing to decide: where there is road data and a minimum feature width,
    the 幹線街路 are the first thing that width is spent on. `road_cut` returns
    None where PLATEAU has no tran.
    """
    roads = (
        PlateauRoadProvider().road_cut(
            proj, min_feature_mm,
            outline=clip_mm if clip_mm is not None else proj.grid_box(),
        )
        if min_feature_mm > 0 else None
    )
    bodies: list[Body] = []
    building_body = PlateauBuildingProvider().building_body(
        proj, building_scale, min_feature_mm,
        clip=_building_clip(structure_clip, roads, proj),
    )
    if building_body is not None:
        bodies.append(building_body)
    bridge_body = PlateauBridgeProvider().bridge_body(
        proj, min_feature_mm, clip=structure_clip
    )
    if bridge_body is not None:
        bodies.append(bridge_body)
    return bodies


def _track_bodies(
    track, region: Region, proj, clip_ll,
    width_mm: float, height_mm: float, min_feature_mm: float,
) -> list[Body]:
    """The GPX ridge, clipped to the terrain that was actually built.

    A custom outline may cut the track, so clipping to it is what keeps the
    ridge from overhanging the base; each in-area piece becomes its own sweep.
    The ridge is kept at least one nozzle wide so it does not split.
    """
    extent = proj.grid.bbox
    if region.is_plain:
        segments = clip_track(track, extent)
    else:
        # Outline ∩ fetched grid: the outline can poke a sub-pixel past the
        # DEM crop at the corners that touch the fetch bbox.
        segments = clip_track_to_polygon(track, clip_ll.intersection(box(*extent)))
    ridges = []
    for seg in segments:
        try:
            ridges.append(track_ridge(
                seg, proj, max(width_mm, min_feature_mm), height_mm
            ))
        except ValueError:
            pass  # sliver that only grazes the border: nothing to sweep
    if not ridges:
        return []
    return [Body(trimesh.util.concatenate(ridges), "track")]


def _front_edge(region: Region, proj) -> tuple[float, float]:
    """The x span of the model's front bottom edge, in the print frame.

    The front edge lies on y=0 there, and this is what the 銘板 and the 出典
    stamp are laid out along (a hexagon's flat bottom edge is its middle half).
    """
    if region.is_plain:
        return 0.0, float(proj.x_of(proj.grid.bbox[2]))
    hw, _ = region.half_extents_m
    w = 2.0 * hw * proj.scale
    return (0.25 * w, 0.75 * w) if region.shape == "hex" else (0.0, w)


class BuiltModel(NamedTuple):
    bodies: list[Body]
    colors: dict[str, str]
    credit_full: str
    credit_ascii: str
    mix: MixPlan | None = None


def build_model(
    file: UploadFile = File(...),
    size_mm: float = Form(120.0, gt=0, le=500),
    vertical_scale: float = Form(1.0, gt=0, le=50),
    base_thickness_mm: float = Form(3.0, ge=0, le=50),
    track_width_mm: float = Form(1.2, ge=0, le=20),
    track_height_mm: float = Form(1.5, ge=0, le=20),
    include_track: bool = Form(True),
    include_buildings: bool = Form(False),
    building_scale: float = Form(1.0, ge=0, le=100),
    min_feature_mm: float = Form(0.8, ge=0, le=10),
    min_color_mm: float = Form(0.0, ge=0, le=20),
    terrain_color: str = Form("#c2b280"),
    track_color: str = Form("#dc4628"),
    building_color: str = Form("#b0b0b0"),
    filaments: str = Form(""),
    dem_zoom: int = Form(MAX_ZOOM, ge=MIN_ZOOM, le=MAX_ZOOM),
    grid_max: int = Form(1000, ge=50, le=2000),
    bbox: str = Form(""),
    time_range: str = Form(""),
    shape: str = Form("rect"),
    rotation_deg: float = Form(0.0),
    plate_svg: UploadFile | None = File(None),
    plate_center: str = Form(""),
    plate_width_mm: float = Form(40.0, gt=0, le=1000),
    plate_depth_mm: float = Form(16.0, gt=0, le=1000),
    plate_rotation_deg: float = Form(0.0),
    plate_relief_mm: float = Form(0.6, ge=0, le=20),
    fmt: str = Form("stl"),
) -> BuiltModel:
    """GPX -> terrain solid (+ land-use color, + track ridge) -> printable file.

    Land-use colouring is always applied where data covers the area; only its
    printed detail is tunable (`min_color_mm`, 0 = paint the raw cells).

    `filaments` ("#rrggbb,…", one per extruder) turns on colour mixing: every
    layer's colour is matched to those filaments and the 3MF carries the
    result as PrusaSlicer virtual extruders (colormix.py). Empty leaves the
    filament assignment to the slicer.

    `min_feature_mm` is the narrowest thing the printer can lay down, and it
    drives the whole printability massing: 0 switches that off and prints the
    shapes as they come. `include_buildings` masses PLATEAU buildings and
    bridges — zoomed in each keeps its own shape, thickened until nothing is
    finer than that width; zoomed out, where the nozzle is tens of metres of
    ground and nothing of a building's own shape can print, they merge into
    flat-topped city blocks instead (massing.keeps_its_shape) — and cuts the
    幹線街路 back through the massing at the same width, the only way an
    arterial reads below about 1:40,000. None of it takes a threshold anyone
    chose; see roads.py. Past
    `STRUCTURE_LIMIT_M_PER_MM` the whole structure layer is skipped, and the
    出典 then names only the sources the model really used.

    `time_range` ("start,end" in epoch seconds) trims the GPX to one leg of the
    outing before anything else: the automatic extent follows the trimmed track.

    `bbox` ("min_lon,min_lat,max_lon,max_lat") overrides the automatic
    track-plus-margin extent. `shape` (rect / square / hex) and `rotation_deg`
    (CCW) turn that bbox into the print outline: a square or regular hexagon is
    inscribed in the bbox, the outline is rotated about its centre on the map,
    everything is clipped to it, and the finished model is rotated back so the
    outline prints axis-aligned.

    A `plate_svg` upload adds a 銘板 with the SVG artwork raised on top
    (auto-fitted; text must be outlined to paths by the design tool): a flat
    pad on the map itself at `plate_center` ("lon,lat"), `plate_width_mm` x
    `plate_depth_mm` and turned by `plate_rotation_deg` (CCW *relative to the
    model outline*, so rotating the model carries the plate with it).
    """
    try:
        if fmt not in jobs.FORMATS:
            raise ValueError(f"unsupported format: {fmt}")
        filament_colors = parse_filaments(filaments)
        report.stage("terrain")
        track = parse_gpx(_read_upload(file, MAX_GPX_BYTES, "GPXファイル"))
        if time_range:
            track = trim_track(track, *parse_time_range_param(time_range))
        plate_data = (_read_upload(plate_svg, MAX_SVG_BYTES, "銘板のSVG")
                      if plate_svg is not None else b"")
        area = parse_bbox_param(bbox) if bbox else expand_bbox(track.bbox)
        region = Region(
            bbox=area,
            shape=parse_shape_param(shape),
            rotation_deg=parse_rotation_param(rotation_deg),
        )
        grid = fetch_elevation_grid(region.fetch_bbox(), zoom=dem_zoom, grid_max=grid_max)
        proj = make_projection(
            grid,
            MeshParams(
                size_mm=size_mm,
                vertical_scale=vertical_scale,
                base_thickness_mm=base_thickness_mm,
            ),
            # size_mm applies to the requested outline itself (not the fetched
            # grid, which can snap a hair wider at DEM pixel edges) so the
            # frontend's live scale readout is exactly the printed scale.
            span_m=region.span_m,
        )
        clip_ll = clip_mm = None
        if not region.is_plain:
            clip_ll = region.polygon_lonlat()   # for the track (lon/lat)
            clip_mm = region.polygon_mm(proj)   # for terrain / buildings / bridges

        # 銘板: worked out before the terrain is built, because the map has to
        # be routed out under it — the plaque is a plate let into a pocket, not
        # something sitting on the surface. The bodies themselves come last
        # (they are built straight in the print frame, so they must not be
        # caught by the rotation below).
        plate = _plate_plan(
            plate_data, plate_center, plate_width_mm, plate_depth_mm,
            plate_rotation_deg, plate_relief_mm, base_thickness_mm, region, proj,
        )
        if plate is not None:
            proj.flatten_under(plate.footprint, plate.levels.pocket)
        structure_clip = _structure_clip(clip_mm, plate, proj)

        report.stage("landuse")
        bodies, landuse = _terrain_bodies(proj, min_color_mm, clip_mm)
        # The geological map is only in the model where lava was painted from it.
        geology = any("lava" in body.face_labels() for body in bodies)
        # Requested *and* fine enough to show; below, the credit names what
        # was actually used rather than what was asked for.
        structures = include_buildings and _structures_can_show(proj)
        if include_buildings and not structures:
            report.warn("buildings", "scale")
        if structures:
            report.stage("structures")
            bodies += _structure_bodies(
                proj, building_scale, min_feature_mm, clip_mm, structure_clip
            )
        report.stage("model")
        if include_track:
            bodies += _track_bodies(
                track, region, proj, clip_ll,
                track_width_mm, track_height_mm, min_feature_mm,
            )

        # Rotate the scene back so the outline prints axis-aligned at origin.
        region.to_print_frame(bodies, proj)

        # 出典刻印 (always on — the data licenses require attribution): the
        # formal 出典 sentence debossed on the underside travels with the
        # print itself; the same sentence rides in the file metadata.
        px0, px1 = _front_edge(region, proj)
        engrave_credit(
            bodies, landuse, structures, px0, px1, base_thickness_mm, geology,
        )

        if plate is not None:
            bodies += nameplate_bodies(plate.ink, plate.tile, plate.at, plate.levels)

        # "terrain" label (land-use off) maps to the user's terrain color; the
        # nameplate tile follows it so only the artwork stands out (in the
        # fixed label colour from DEFAULT_COLORS).
        colors = {
            "terrain": terrain_color, "track": track_color,
            "building": building_color, "plate": terrain_color,
        }
        mix = None
        if filament_colors:
            mix = plan_mix(bodies, {**DEFAULT_COLORS, **colors}, filament_colors)
            # From here on every format shows what the filaments will give
            # rather than what was asked of them.
            colors |= mix.colors
        return BuiltModel(bodies, colors, formal_credit(landuse, structures, geology),
                          ascii_credit(landuse, structures, geology), mix)
    except requests.RequestException:
        raise HTTPException(502, "標高データを取得できませんでした。時間をおいて再試行してください。")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


def submit_generation(request: Request, **params):
    gpx = _read_upload(params.pop("file"), MAX_GPX_BYTES, "GPXファイル")
    svg = params.pop("plate_svg", None)
    svg_data = _read_upload(svg, MAX_SVG_BYTES, "銘板のSVG") if svg else b""
    if params["fmt"] not in jobs.FORMATS:
        raise HTTPException(400, "unsupported format")
    state = jobs.manager.submit(params, gpx, svg_data, request.headers.get("Idempotency-Key"))
    return JSONResponse(state, status_code=202,
                        headers={"Location": f'/api/jobs/{state["id"]}', "Cache-Control": "no-store"})


# Reuse the exact typed multipart fields and bounds of the pipeline. Keeping a
# single signature prevents the API and the worker's options from diverging.
submit_generation.__signature__ = inspect.Signature(
    [inspect.Parameter("request", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=Request),
     *inspect.signature(build_model, eval_str=True).parameters.values()], return_annotation=Response,
)
router.post("/generate", status_code=202, response_model=None)(submit_generation)


@router.get("/jobs/{job_id}")
def job_status(job_id: str):
    return JSONResponse(jobs.manager.snapshot(job_id), headers={"Cache-Control": "no-store"})


@router.delete("/jobs/{job_id}", status_code=204)
def cancel_job(job_id: str):
    jobs.manager.cancel(job_id)
    return Response(status_code=204, headers={"Cache-Control": "no-store"})


@router.get("/jobs/{job_id}/files/{fmt}")
def job_file(job_id: str, fmt: str):
    stream = jobs.manager.open_artifact(job_id, fmt)
    content_type, ext = jobs.FORMATS[fmt]
    size = os.fstat(stream.fileno()).st_size

    def chunks():
        try:
            while data := stream.read(1024 * 1024):
                yield data
        finally:
            stream.close()

    return StreamingResponse(chunks(), media_type=content_type,
                             background=BackgroundTask(stream.close), headers={
        "Content-Length": str(size), "Cache-Control": "private, no-store",
        "Content-Disposition": f'attachment; filename="footprint.{ext}"',
        "X-Content-Type-Options": "nosniff",
    })
