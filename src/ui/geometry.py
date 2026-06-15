"""Coordinate-plane geometry for the demo cluster sector petals.

Site latitude/longitude are projected to a local metric plane (meters,
centered on the cluster). Each cell is rendered as a circular sector
(antenna petal) anchored at its site point and pointing along its azimuth.
This is a coordinate plane, NOT a geographic map tile.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

_EARTH_M_PER_DEG_LAT = 110_540.0
_EARTH_M_PER_DEG_LON = 111_320.0

SECTOR_RADIUS_M = 160.0
SECTOR_HALF_ANGLE_DEG = 52.0
SECTOR_APEX_OFFSET_M = 18.0
ARC_STEPS = 22


@dataclass
class CellGeom:
    cell_id: str
    site_id: str
    site_x: float
    site_y: float
    azimuth_deg: float
    xs: list[float] = field(default_factory=list)
    ys: list[float] = field(default_factory=list)


@dataclass
class ClusterGeom:
    cells: dict[str, CellGeom]
    site_points: dict[str, tuple[float, float]]
    order: list[str]

    def bounds(self) -> tuple[float, float, float, float]:
        xs = [c.xs for c in self.cells.values()]
        ys = [c.ys for c in self.cells.values()]
        flat_x = [v for arr in xs for v in arr]
        flat_y = [v for arr in ys for v in arr]
        return min(flat_x), max(flat_x), min(flat_y), max(flat_y)


def project_latlon(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
    """Equirectangular projection to local meters around (lat0, lon0)."""
    x = (lon - lon0) * _EARTH_M_PER_DEG_LON * math.cos(math.radians(lat0))
    y = (lat - lat0) * _EARTH_M_PER_DEG_LAT
    return x, y


def sector_polygon(
    cx: float,
    cy: float,
    azimuth_deg: float,
    radius: float = SECTOR_RADIUS_M,
    half_angle_deg: float = SECTOR_HALF_ANGLE_DEG,
    apex_offset: float = SECTOR_APEX_OFFSET_M,
) -> tuple[list[float], list[float]]:
    """Filled circular-sector polygon pointing along a compass azimuth.

    Azimuth is a compass bearing (0 = north, clockwise). It is converted to
    standard math angle (counter-clockwise from +x axis).
    """
    bearing = math.radians(90.0 - azimuth_deg)
    apex_x = cx + apex_offset * math.cos(bearing)
    apex_y = cy + apex_offset * math.sin(bearing)

    half = math.radians(half_angle_deg)
    angles = np.linspace(bearing - half, bearing + half, ARC_STEPS)
    xs = [apex_x]
    ys = [apex_y]
    for a in angles:
        xs.append(apex_x + radius * math.cos(a))
        ys.append(apex_y + radius * math.sin(a))
    xs.append(apex_x)
    ys.append(apex_y)
    return xs, ys


def build_cluster_geometry(sites: list[dict], cell_azimuth: dict[str, float]) -> ClusterGeom:
    """Build sector geometry for every demo cell.

    sites: list from demo_cluster.json (site_id, latitude, longitude, cells).
    cell_azimuth: cell_id -> azimuth degrees (from NetworkData.cm_azimuth).
    """
    lat0 = float(np.mean([s["latitude"] for s in sites]))
    lon0 = float(np.mean([s["longitude"] for s in sites]))

    cells: dict[str, CellGeom] = {}
    site_points: dict[str, tuple[float, float]] = {}
    order: list[str] = []

    for site in sites:
        sx, sy = project_latlon(site["latitude"], site["longitude"], lat0, lon0)
        site_points[site["site_id"]] = (sx, sy)
        for cid in site["cells"]:
            az = float(cell_azimuth.get(cid, 0.0))
            xs, ys = sector_polygon(sx, sy, az)
            cells[cid] = CellGeom(
                cell_id=cid,
                site_id=site["site_id"],
                site_x=sx,
                site_y=sy,
                azimuth_deg=az,
                xs=xs,
                ys=ys,
            )
            order.append(cid)

    return ClusterGeom(cells=cells, site_points=site_points, order=order)
