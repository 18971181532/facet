"""A picture of a two-variable program, drawn with no plotting library.

The figure is not decoration: the polygon is the feasible region obtained by
clipping a box with every constraint, the shading is coverage counted over a
3x3 sample grid, and the red path is the sequence of basic feasible solutions
the simplex actually visited.  If the drawing and the solver disagreed, the
drawing would be the thing that is wrong -- which is why the vertices are
computed by the same half-plane intersection the verifier's tests use.

Only two decision variables are supported.  That is a deliberate ceiling: this
is a diagnostic for small models, not a chart engine.
"""

from __future__ import annotations

import struct
import zlib
from typing import List, Optional, Sequence, Tuple

from .model import Model
from .rational import ZERO, Fraction
from .solve import Outcome

Point = Tuple[float, float]


class PlotError(ValueError):
    pass


def save(model: Model, outcome: Outcome, path: str, width: int = 900,
         height: int = 580) -> str:
    data = png(model, outcome, width, height)
    with open(path, "wb") as handle:
        handle.write(data)
    return path


def png(model: Model, outcome: Outcome, width: int = 900, height: int = 580) -> bytes:
    canvas = _Canvas(width, height)
    _draw(canvas, model, outcome)
    return canvas.png()


# ---------------------------------------------------------------------------
# The geometry
# ---------------------------------------------------------------------------


def half_planes(model: Model, names: Sequence[str]) -> List[Tuple[float, float, float, int]]:
    """Every constraint as ``a.x + b.y <= c``, plus the box on the variables."""
    first, second = names
    planes: List[Tuple[float, float, float, int]] = []
    for row in model.rows:
        a = row.coeffs.get(first, ZERO)
        b = row.coeffs.get(second, ZERO)
        if a == 0 and b == 0:
            continue
        rhs = row.rhs
        if row.sense == "<=":
            planes.append((float(a), float(b), float(rhs), 1))
        elif row.sense == ">=":
            planes.append((-float(a), -float(b), -float(rhs), 1))
        else:
            planes.append((float(a), float(b), float(rhs), 1))
            planes.append((-float(a), -float(b), -float(rhs), 1))
    for index, name in ((0, first), (1, second)):
        var = model.variables[name]
        if var.lower is not None:
            vector = [0.0, 0.0]
            vector[index] = -1.0
            planes.append((vector[0], vector[1], -float(var.lower), 1))
        if var.upper is not None:
            vector = [0.0, 0.0]
            vector[index] = 1.0
            planes.append((vector[0], vector[1], float(var.upper), 1))
    return planes


def feasible_polygon(planes: Sequence[Tuple[float, float, float, int]],
                     box: float = 1.0e4) -> List[Point]:
    polygon: List[Point] = [(-box, -box), (box, -box), (box, box), (-box, box)]
    for a, b, c, _ in planes:
        polygon = _clip(polygon, a, b, c)
        if not polygon:
            return []
    return _dedupe(polygon)


def _clip(polygon: List[Point], a: float, b: float, c: float) -> List[Point]:
    if not polygon:
        return []
    out: List[Point] = []
    count = len(polygon)
    for index in range(count):
        current = polygon[index]
        following = polygon[(index + 1) % count]
        inside_now = a * current[0] + b * current[1] <= c + 1e-12
        inside_next = a * following[0] + b * following[1] <= c + 1e-12
        if inside_now:
            out.append(current)
        if inside_now != inside_next:
            edge = _intersect(current, following, a, b, c)
            if edge is not None:
                out.append(edge)
    return out


def _intersect(p: Point, q: Point, a: float, b: float, c: float) -> Optional[Point]:
    dp = a * p[0] + b * p[1] - c
    dq = a * q[0] + b * q[1] - c
    if dp == dq:
        return None
    t = dp / (dp - dq)
    return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))


def _dedupe(points: List[Point]) -> List[Point]:
    out: List[Point] = []
    for point in points:
        if not out or abs(point[0] - out[-1][0]) > 1e-9 or abs(point[1] - out[-1][1]) > 1e-9:
            out.append(point)
    if len(out) > 1 and abs(out[0][0] - out[-1][0]) < 1e-9 and abs(out[0][1] - out[-1][1]) < 1e-9:
        out.pop()
    return out


# ---------------------------------------------------------------------------
# The drawing
# ---------------------------------------------------------------------------

BACKGROUND = (255, 255, 255)
GRID = (232, 238, 245)
AXIS = (120, 134, 150)
REGION = (214, 229, 244)
CONSTRAINT = (108, 138, 168)
CONTOUR = (196, 174, 138)
PATH = (176, 84, 30)
OPTIMUM = (176, 48, 42)


class _Canvas:
    """An RGB buffer with the four primitives the figure needs."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.pixels = bytearray(bytes(BACKGROUND) * (width * height))
        self._samples = [(0.5, 0.5), (0.17, 0.17), (0.83, 0.17), (0.17, 0.83), (0.83, 0.83),
                         (0.5, 0.17), (0.5, 0.83), (0.17, 0.5), (0.83, 0.5)]

    def blend(self, x: int, y: int, colour: Tuple[int, int, int], alpha: float) -> None:
        if alpha <= 0 or x < 0 or y < 0 or x >= self.width or y >= self.height:
            return
        index = (y * self.width + x) * 3
        if alpha >= 1:
            self.pixels[index:index + 3] = bytes(colour)
            return
        for channel in range(3):
            old = self.pixels[index + channel]
            self.pixels[index + channel] = int(old + (colour[channel] - old) * alpha + 0.5)

    def polygon(self, points: Sequence[Point], colour: Tuple[int, int, int]) -> None:
        if len(points) < 3:
            return
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        left = max(0, int(min(xs)))
        right = min(self.width - 1, int(max(xs)) + 1)
        top = max(0, int(min(ys)))
        bottom = min(self.height - 1, int(max(ys)) + 1)
        count = len(points)
        for y in range(top, bottom + 1):
            for x in range(left, right + 1):
                hits = 0
                for dx, dy in self._samples:
                    if _inside(points, x + dx, y + dy):
                        hits += 1
                if hits:
                    self.blend(x, y, colour, hits / len(self._samples))

    def segment(self, p: Point, q: Point, colour: Tuple[int, int, int],
                thickness: float = 1.4) -> None:
        x0, y0 = p
        x1, y1 = q
        left = max(0, int(min(x0, x1) - thickness - 1))
        right = min(self.width - 1, int(max(x0, x1) + thickness + 1))
        top = max(0, int(min(y0, y1) - thickness - 1))
        bottom = min(self.height - 1, int(max(y0, y1) + thickness + 1))
        for y in range(top, bottom + 1):
            for x in range(left, right + 1):
                distance = _distance(x + 0.5, y + 0.5, p, q)
                coverage = max(0.0, min(1.0, thickness + 0.5 - distance))
                if coverage:
                    self.blend(x, y, colour, coverage)

    def disc(self, centre: Point, radius: float, colour: Tuple[int, int, int],
             ring: Optional[Tuple[int, int, int]] = None) -> None:
        left = max(0, int(centre[0] - radius - 2))
        right = min(self.width - 1, int(centre[0] + radius + 2))
        top = max(0, int(centre[1] - radius - 2))
        bottom = min(self.height - 1, int(centre[1] + radius + 2))
        for y in range(top, bottom + 1):
            for x in range(left, right + 1):
                distance = ((x + 0.5 - centre[0]) ** 2 + (y + 0.5 - centre[1]) ** 2) ** 0.5
                if ring is not None and distance <= radius + 2.2:
                    self.blend(x, y, ring, max(0.0, min(1.0, radius + 2.0 - distance)))
                self.blend(x, y, colour, max(0.0, min(1.0, radius + 0.5 - distance)))

    def png(self) -> bytes:
        raw = bytearray()
        stride = self.width * 3
        for y in range(self.height):
            raw.append(0)
            raw.extend(self.pixels[y * stride:(y + 1) * stride])

        def chunk(tag: bytes, payload: bytes) -> bytes:
            return (struct.pack(">I", len(payload)) + tag + payload
                    + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))

        header = struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))


def _inside(polygon: Sequence[Point], x: float, y: float) -> bool:
    result = False
    count = len(polygon)
    for index in range(count):
        x0, y0 = polygon[index]
        x1, y1 = polygon[(index + 1) % count]
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            result = not result
    return result


def _distance(x: float, y: float, p: Point, q: Point) -> float:
    dx = q[0] - p[0]
    dy = q[1] - p[1]
    length = dx * dx + dy * dy
    if length == 0:
        return ((x - p[0]) ** 2 + (y - p[1]) ** 2) ** 0.5
    t = max(0.0, min(1.0, ((x - p[0]) * dx + (y - p[1]) * dy) / length))
    return ((x - (p[0] + t * dx)) ** 2 + (y - (p[1] + t * dy)) ** 2) ** 0.5


def _draw(canvas: _Canvas, model: Model, outcome: Outcome) -> None:
    names = list(model.variables)
    if len(names) != 2:
        raise PlotError(f"a plot needs exactly two variables, this model has {len(names)}")
    if outcome.status != "optimal" or outcome.x is None:
        raise PlotError("only a solved model can be drawn")
    planes = half_planes(model, names)
    polygon = feasible_polygon(planes)
    if len(polygon) < 2:
        raise PlotError("the feasible region is empty or unbounded beyond the drawing box")

    optimum = (float(outcome.x[names[0]]), float(outcome.x[names[1]]))
    xs = [point[0] for point in polygon] + [optimum[0]]
    ys = [point[1] for point in polygon] + [optimum[1]]
    low_x, high_x = min(xs), max(xs)
    low_y, high_y = min(ys), max(ys)
    span_x = max(high_x - low_x, 1e-6)
    span_y = max(high_y - low_y, 1e-6)
    low_x -= span_x * 0.18
    high_x += span_x * 0.18
    low_y -= span_y * 0.18
    high_y += span_y * 0.18

    def to_pixel(point: Point) -> Point:
        px = (point[0] - low_x) / (high_x - low_x) * (canvas.width - 1)
        py = (high_y - point[1]) / (high_y - low_y) * (canvas.height - 1)
        return (px, py)

    for step in range(1, 10):
        x = low_x + (high_x - low_x) * step / 10
        canvas.segment(to_pixel((x, low_y)), to_pixel((x, high_y)), GRID, 0.8)
        y = low_y + (high_y - low_y) * step / 10
        canvas.segment(to_pixel((low_x, y)), to_pixel((high_x, y)), GRID, 0.8)
    canvas.segment(to_pixel((0.0, low_y)), to_pixel((0.0, high_y)), AXIS, 1.1)
    canvas.segment(to_pixel((low_x, 0.0)), to_pixel((high_x, 0.0)), AXIS, 1.1)

    canvas.polygon([to_pixel(point) for point in polygon], REGION)

    for a, b, c, _ in planes:
        crossings = _line_in_box(a, b, c, low_x, high_x, low_y, high_y)
        if len(crossings) == 2:
            canvas.segment(to_pixel(crossings[0]), to_pixel(crossings[1]), CONSTRAINT, 1.3)

    weights = model.objective
    value = float(outcome.objective or 0)
    direction = model.direction()
    for offset in (-1.0, 0.0, 1.0):
        level = value + offset * max(abs(value), 1.0) * 0.12 * direction
        a = float(weights.get(names[0], ZERO))
        b = float(weights.get(names[1], ZERO))
        if a == 0 and b == 0:
            continue
        crossings = _line_in_box(a, b, level, low_x, high_x, low_y, high_y)
        if len(crossings) == 2:
            canvas.segment(to_pixel(crossings[0]), to_pixel(crossings[1]), CONTOUR,
                           0.9 if offset else 1.6)

    path = outcome.path or []
    pixels = [to_pixel((float(point[names[0]]), float(point[names[1]]))) for point in path]
    for index in range(len(pixels) - 1):
        canvas.segment(pixels[index], pixels[index + 1], PATH, 2.2)
    for pixel in pixels[:-1]:
        canvas.disc(pixel, 3.2, PATH, ring=(255, 255, 255))

    canvas.disc(to_pixel(optimum), 6.5, OPTIMUM, ring=(255, 255, 255))


def _line_in_box(a: float, b: float, c: float, low_x: float, high_x: float,
                 low_y: float, high_y: float) -> List[Point]:
    points: List[Point] = []
    if abs(b) > 1e-12:
        for x in (low_x, high_x):
            y = (c - a * x) / b
            if low_y - 1e-9 <= y <= high_y + 1e-9:
                points.append((x, y))
    if abs(a) > 1e-12:
        for y in (low_y, high_y):
            x = (c - b * y) / a
            if low_x - 1e-9 <= x <= high_x + 1e-9:
                points.append((x, y))
    unique: List[Point] = []
    for point in points:
        if not any(abs(point[0] - other[0]) < 1e-9 and abs(point[1] - other[1]) < 1e-9
                   for other in unique):
            unique.append(point)
    return unique


__all__ = ["save", "png", "feasible_polygon", "half_planes", "PlotError"]
