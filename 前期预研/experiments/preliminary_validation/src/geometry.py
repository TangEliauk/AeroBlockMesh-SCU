"""Validated planar geometry with the supplied code's observation and reward."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from functools import lru_cache
import math
from typing import Dict, List, Tuple

import numpy as np
import triangle as tr
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import split, unary_union


@lru_cache(maxsize=8192)
def normalize_polygon(polygon: Polygon, tolerance: float = 1e-9) -> Polygon:
    """Canonical CCW ring without redundant points; never discard components."""
    if not isinstance(polygon, Polygon):
        raise ValueError("Expected one connected Polygon; components cannot be discarded")
    if polygon.is_empty or not polygon.is_valid or not np.isfinite(polygon.area) or polygon.area <= 0:
        raise ValueError("Polygon must be nonempty, valid, and have positive finite area")
    if polygon.interiors:
        raise ValueError("Holes are outside the planar rectangle-union reproduction task")
    coords = np.asarray(polygon.exterior.coords[:-1], dtype=np.float64)
    if not np.isfinite(coords).all():
        raise ValueError("Polygon coordinates must be finite")
    scale = max(float(np.ptp(coords[:, 0])), float(np.ptp(coords[:, 1])), 1.0)
    atol = tolerance * scale
    cleaned = []
    for point in coords:
        if not cleaned or np.linalg.norm(point - cleaned[-1]) > atol:
            cleaned.append(point)
    if len(cleaned) > 1 and np.linalg.norm(cleaned[0] - cleaned[-1]) <= atol:
        cleaned.pop()
    changed = True
    while changed and len(cleaned) >= 3:
        changed = False
        remaining = []
        for i, point in enumerate(cleaned):
            incoming = point - cleaned[i - 1]
            outgoing = cleaned[(i + 1) % len(cleaned)] - point
            cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0]
            bound = atol * max(np.linalg.norm(incoming), np.linalg.norm(outgoing), atol)
            if abs(cross) <= bound and np.dot(incoming, outgoing) >= 0:
                changed = True
            else:
                remaining.append(point)
        cleaned = remaining
    if len(cleaned) < 3:
        raise ValueError("Polygon collapses after duplicate/collinear cleanup")
    result = orient(Polygon(cleaned), sign=1.0)
    if not result.is_valid or result.area <= 0:
        raise ValueError("Cleanup produced an invalid polygon")
    if abs(result.area - polygon.area) > max(polygon.area * tolerance * 10, atol * atol):
        raise ValueError("Polygon cleanup changed its area")
    ring = list(result.exterior.coords[:-1])
    first = min(range(len(ring)), key=lambda i: ring[i])
    return Polygon(ring[first:] + ring[:first])


def get_model_vertices(polygon: Polygon) -> np.ndarray:
    """Return true model corners in deterministic CCW ring order."""
    return np.asarray(normalize_polygon(polygon).exterior.coords[:-1], dtype=np.float64)


def assert_axis_aligned(polygon: Polygon, tolerance: float = 1e-8) -> None:
    coords = get_model_vertices(polygon)
    delta = np.roll(coords, -1, axis=0) - coords
    scale = max(float(np.ptp(coords, axis=0).max()), 1.0)
    if np.any((np.abs(delta[:, 0]) > tolerance * scale) & (np.abs(delta[:, 1]) > tolerance * scale)):
        raise ValueError("This environment requires straight, axis-aligned polygon edges")


def polygon_to_vertices_edges(polygon: Polygon) -> Tuple[np.ndarray, np.ndarray]:
    coords = get_model_vertices(polygon)
    return coords, np.asarray([(i, (i + 1) % len(coords)) for i in range(len(coords))], dtype=np.int64)


@lru_cache(maxsize=8192)
def triangulate_polygon(polygon: Polygon, max_area: float | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """Validated constrained coarse mesh; no convex-hull Delaunay fallback.

    Add exactly representable edge midpoints and a strict interior seed.
    Use bounded area refinement only for lattice-aligned edges. For generic
    floating-point edges use constrained triangulation without refinement.
    """
    polygon = normalize_polygon(polygon)
    corners = get_model_vertices(polygon)
    if max_area is None:
        max_area = polygon.area / 10.0
    if not np.isfinite(max_area) or max_area <= 0:
        raise ValueError("max_area must be positive and finite")
    boundary_points = []
    for start, end in zip(corners, np.roll(corners, -1, axis=0)):
        boundary_points.append(start)
        exact_midpoint = [(Fraction(float(a)) + Fraction(float(b))) / 2 for a, b in zip(start, end, strict=True)]
        midpoint = [float(component) for component in exact_midpoint]
        if all(Fraction(rounded) == exact for rounded, exact in zip(midpoint, exact_midpoint, strict=True)):
            boundary_points.append(midpoint)
    boundary_points = np.asarray(boundary_points, dtype=np.float64)
    interior = np.asarray(polygon.representative_point().coords[0], dtype=np.float64)
    input_vertices = np.vstack([boundary_points, interior])
    n_boundary = len(boundary_points)
    segments = np.asarray([(i, (i + 1) % n_boundary) for i in range(n_boundary)], dtype=np.int32)
    dx, dy = np.abs(np.roll(corners, -1, axis=0) - corners).T
    lattice_edges = np.all((dx == 0.0) | (dy == 0.0) | (dx == dy))
    steiner_budget = 16 * len(corners)
    options = f"pa{max_area:.15g}S{steiner_budget}Q" if lattice_edges else "pQ"
    try:
        output = tr.triangulate({"vertices": input_vertices, "segments": segments}, options)
    except Exception as exc:
        raise RuntimeError("Constrained Triangle meshing failed; no convex-hull fallback is used") from exc
    if "vertices" not in output or "triangles" not in output:
        raise RuntimeError("Triangle returned no valid domain mesh")
    vertices = np.asarray(output["vertices"], dtype=np.float64)
    triangles = np.asarray(output["triangles"], dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 2 or not np.isfinite(vertices).all():
        raise RuntimeError("Triangle returned invalid vertex coordinates")
    if triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles):
        raise RuntimeError("Triangle returned invalid cells")
    if triangles.min() < 0 or triangles.max() >= len(vertices):
        raise RuntimeError("Triangle returned out-of-range cell indices")
    cells = [Polygon(vertices[indices]) for indices in triangles]
    area_tolerance = max(polygon.area * 1e-8, 1e-12)
    if any(cell.area <= 0 or cell.difference(polygon).area > area_tolerance for cell in cells):
        raise RuntimeError("Triangulation contains a degenerate or out-of-domain triangle")
    union = unary_union(cells)
    if (abs(sum(cell.area for cell in cells) - polygon.area) > area_tolerance
            or union.symmetric_difference(polygon).area > area_tolerance):
        raise RuntimeError("Triangulation does not cover the polygon exactly once")
    for corner in corners:
        if np.sum(np.linalg.norm(vertices - corner, axis=1) < 1e-8) != 1:
            raise RuntimeError("A CAD model corner was lost or duplicated in the triangulation")
    return vertices, triangles


def get_vertex_neighbors(triangles: np.ndarray, n_vertices: int | None = None) -> List[List[int]]:
    triangles = np.asarray(triangles, dtype=np.int64)
    if n_vertices is None:
        n_vertices = int(triangles.max()) + 1 if triangles.size else 0
    neighbors = [set() for _ in range(n_vertices)]
    for indices in triangles:
        for a, b in ((indices[0], indices[1]), (indices[1], indices[2]), (indices[2], indices[0])):
            neighbors[int(a)].add(int(b))
            neighbors[int(b)].add(int(a))
    return [sorted(values) for values in neighbors]


def build_graph_from_triangulation(vertices: np.ndarray, triangles: np.ndarray, model_vertices: np.ndarray) -> Dict:
    """Classify CAD corners by coordinates and boundary nodes by edge counts."""
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    model_vertices = np.asarray(model_vertices, dtype=np.float64)
    n_vertices = len(vertices)
    scale = max(float(np.ptp(vertices, axis=0).max()), 1.0)
    tolerance = 1e-8 * scale
    is_model = np.zeros(n_vertices, dtype=bool)
    model_mesh_indices = []
    for corner in model_vertices:
        matches = np.flatnonzero(np.linalg.norm(vertices - corner, axis=1) <= tolerance)
        if len(matches) != 1:
            raise ValueError("Every model vertex must map to exactly one mesh node")
        is_model[matches[0]] = True
        model_mesh_indices.append(int(matches[0]))
    edge_counts = Counter()
    for indices in triangles:
        for a, b in ((indices[0], indices[1]), (indices[1], indices[2]), (indices[2], indices[0])):
            edge_counts[tuple(sorted((int(a), int(b))))] += 1
    if any(count > 2 for count in edge_counts.values()):
        raise ValueError("Non-manifold triangle mesh")
    is_boundary = np.zeros(n_vertices, dtype=bool)
    for edge, count in edge_counts.items():
        if count == 1:
            is_boundary[list(edge)] = True
    if np.any(is_model & ~is_boundary):
        raise ValueError("A model vertex lies off the mesh boundary")
    node_features = np.zeros((n_vertices, 3), dtype=np.float32)
    node_features[~is_boundary, 0] = 1
    node_features[is_boundary & ~is_model, 1] = 1
    node_features[is_model, 2] = 1
    directed_edges = []
    for a, b in edge_counts:
        directed_edges.extend([(a, b), (b, a)])
    edge_index = np.asarray(sorted(directed_edges), dtype=np.int64).T if directed_edges else np.empty((2, 0), dtype=np.int64)
    graph = {
        "node_features": node_features, "edge_index": edge_index,
        "node_positions": vertices.copy(), "n_vertices": n_vertices,
        "is_model_vertex": is_model, "is_boundary": is_boundary,
        "model_vertex_indices": np.asarray(model_mesh_indices, dtype=np.int64),
        "neighbors": get_vertex_neighbors(triangles, n_vertices),
    }
    polygon = normalize_polygon(Polygon(model_vertices))
    observations = np.zeros((n_vertices, 9), dtype=np.float32)
    for index in model_mesh_indices:
        observations[index] = compute_local_observation(index, vertices, model_vertices, polygon, graph)
    graph["observations"] = observations
    return graph


def compute_local_observation(vertex_idx: int, vertices: np.ndarray, model_vertices: np.ndarray,
                              polygon: Polygon, graph: Dict | None = None) -> np.ndarray:
    """Use normalized directions and both bbox ratio features from the ZIP."""
    polygon = normalize_polygon(polygon)
    corners = get_model_vertices(polygon)
    vertex_idx = int(vertex_idx)
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertex_idx < 0 or vertex_idx >= len(vertices):
        raise IndexError("Mesh vertex index out of range")
    vertex = vertices[vertex_idx]
    distances = np.linalg.norm(corners - vertex, axis=1)
    index = int(np.argmin(distances))
    minx, miny, maxx, maxy = polygon.bounds
    width, height = maxx - minx, maxy - miny
    scale = max(width, height)
    if distances[index] > 1e-8 * max(scale, 1.0):
        raise ValueError("Local actor observations are defined only at CAD model vertices")
    incoming = vertex - corners[index - 1]
    outgoing = corners[(index + 1) % len(corners)] - vertex
    cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0]
    turn = np.arctan2(cross, np.dot(incoming, outgoing))
    interior_angle = np.pi - turn
    previous_vector = corners[index - 1] - vertex
    following_vector = corners[(index + 1) % len(corners)] - vertex
    centroid_vector = np.asarray(polygon.centroid.coords[0]) - vertex
    for vector in (previous_vector, following_vector, centroid_vector):
        norm = np.linalg.norm(vector)
        if norm > 1e-8:
            vector /= norm
    ratio = max(width, height) / min(width, height)
    result = np.asarray([*previous_vector, *following_vector, *centroid_vector,
                         interior_angle / (2 * np.pi), min(ratio, 10.0) / 10.0,
                         1.0 / ratio], dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite actor observation")
    return result


DEFAULT_CUT_ANGLES = (0.0, 90.0, 45.0, 135.0)


def normalize_cut_angle(degrees: float) -> float:
    degrees = float(degrees)
    if not math.isfinite(degrees):
        raise ValueError("Cut angle must be finite")
    return degrees % 180.0


def normalize_cut_angles(angles) -> tuple[float, ...]:
    normalized = tuple(normalize_cut_angle(angle) for angle in angles)
    if len(normalized) < 2 or len(set(normalized)) != len(normalized):
        raise ValueError("Provide two or more distinct line angles modulo 180 degrees")
    return normalized


def cut_polygon(polygon: Polygon, vertex: np.ndarray, angle_degrees: float) -> Tuple[Polygon, ...]:
    """Split along the whole line through vertex, measured CCW from +X in degrees."""
    location = np.asarray(vertex, dtype=np.float64)
    if location.shape != (2,) or not np.isfinite(location).all():
        raise ValueError("Cut location must contain two finite coordinates")
    return _cut_polygon(polygon, tuple(location), normalize_cut_angle(angle_degrees))


def split_oblique(polygon: Polygon, vertex, angle: float, extent: float) -> list[Polygon]:
    """Align the cut with the local X axis to keep on-line vertices exact for GEOS."""
    if angle in (45.0, 135.0):
        # The diagonal basis uses only integers before splitting, avoiding
        # loss of collinearity on the generated dyadic grid.
        cosine, sine = 1.0, 1.0 if angle == 45.0 else -1.0
        inverse_scale = 0.5
    else:
        radians = math.radians(angle)
        cosine, sine = math.cos(radians), math.sin(radians)
        inverse_scale = 1.0
    basis = np.array(((cosine, -sine), (sine, cosine)))
    world = np.asarray(polygon.exterior.coords[:-1])
    local = (world - vertex) @ basis
    roundoff = 64 * np.finfo(float).eps * extent
    local[np.abs(local[:, 1]) <= roundoff, 1] = 0.0
    exact_vertices = {tuple(point): corner for point, corner in zip(local, world, strict=True)}
    low, high = local[:, 0].min() - extent, local[:, 0].max() + extent
    result = split(Polygon(local), LineString([(low, 0.0), (high, 0.0)]))
    parts = []
    for part in result.geoms:
        corners = np.asarray(part.exterior.coords[:-1])
        restored = (corners @ basis.T) * inverse_scale + vertex
        for index, corner in enumerate(corners):
            if tuple(corner) in exact_vertices:
                restored[index] = exact_vertices[tuple(corner)]
        parts.append(Polygon(restored))
    return parts


@lru_cache(maxsize=32768)
def _cut_polygon(polygon: Polygon, vertex: tuple, angle: float) -> Tuple[Polygon, ...]:
    polygon = normalize_polygon(polygon)
    vertex = np.asarray(vertex, dtype=np.float64)
    minx, miny, maxx, maxy = polygon.bounds
    extent = max(maxx - minx, maxy - miny, 1.0)
    if polygon.boundary.distance(Point(vertex)) > 1e-8 * extent:
        raise ValueError("A cut must start at a model boundary location")
    if angle in (0.0, 90.0):
        if angle == 0.0:
            line = LineString([(minx - extent, vertex[1]), (maxx + extent, vertex[1])])
        else:
            line = LineString([(vertex[0], miny - extent), (vertex[0], maxy + extent)])
        output = split(polygon, line).geoms
    else:
        output = split_oblique(polygon, vertex, angle, extent)
    area_floor = 64 * np.finfo(float).eps * polygon.area
    parts = [normalize_polygon(part) for part in output if isinstance(part, Polygon) and part.area > area_floor]
    if len(parts) <= 1:
        return (polygon,)
    tolerance = max(polygon.area * 1e-8, 1e-12)
    union = unary_union(parts)
    if (abs(sum(part.area for part in parts) - polygon.area) > tolerance
            or union.symmetric_difference(polygon).area > tolerance):
        raise RuntimeError("Cut failed area/coverage conservation")
    return tuple(parts)


@lru_cache(maxsize=8192)
def is_quadrilateral(polygon: Polygon, tolerance: float = 1e-6) -> bool:
    if not isinstance(polygon, Polygon) or polygon.interiors or not polygon.is_valid or polygon.is_empty:
        return False
    try:
        return len(get_model_vertices(normalize_polygon(polygon, tolerance))) == 4
    except ValueError:
        return False


def compute_aspect_ratio(polygon: Polygon) -> float:
    minx, miny, maxx, maxy = polygon.bounds
    width, height = maxx - minx, maxy - miny
    if width <= 0 or height <= 0:
        raise ValueError("Positive bounding-box extents are required")
    return max(width, height) / min(width, height)


def compute_reward(parts: Tuple[Polygon, ...], original_area: float | None = None) -> float:
    """Preserve the supplied geometry.py reward, including -10 for no-ops."""
    if not parts or len(parts) == 1:
        return -10.0
    areas = np.asarray([part.area for part in parts], dtype=np.float64)
    if not np.isfinite(areas).all() or np.any(areas <= 0):
        raise ValueError("Reward parts must have positive finite areas")
    if original_area is not None and not np.isclose(areas.sum(), original_area, rtol=1e-8, atol=1e-10):
        raise ValueError("Reward parts do not conserve the original area")
    ratios = np.asarray([compute_aspect_ratio(part) for part in parts])
    n_parts = len(parts)
    n_quads = sum(is_quadrilateral(part) for part in parts)
    aspect_term = np.sqrt(np.mean(1.0 / ratios ** 2))
    variance_term = np.sum((areas - areas.mean()) ** 2) / np.sum(areas)
    return float(3 * aspect_term * np.sqrt(max(0.0, 1.0 - variance_term))
                 + 10 * n_quads / n_parts - 1)
