"""Накопительная карта занятости из сканов лидара с известной позой."""

from array import array
import math

import numpy as np
from nav_msgs.msg import OccupancyGrid


RESOLUTION = 0.05
MAP_MARGIN = 1.0
MAX_MAPPING_RANGE = 6.0
OCCUPIED_EVIDENCE = 4


class LidarMap:
    def __init__(self):
        self.origin = np.zeros(2, dtype=int)
        self.evidence = np.zeros((0, 0), dtype=np.int8)

    def cover(self, lower, upper):
        """Расширяет карту вокруг наблюдений или цели, сохраняя старые клетки."""
        size = np.array(self.evidence.shape[::-1])
        lower = np.floor((np.asarray(lower) - MAP_MARGIN) / RESOLUTION).astype(int)
        upper = np.ceil((np.asarray(upper) + MAP_MARGIN) / RESOLUTION).astype(int)
        if self.evidence.size:
            lower = np.minimum(lower, self.origin)
            upper = np.maximum(upper, self.origin + size)
            if np.array_equal(lower, self.origin) and np.array_equal(upper - lower, size):
                return False

        # Растём блоками по метру, чтобы Nav2 не перестраивал сетку на каждом скане.
        cells_per_meter = round(1.0 / RESOLUTION)
        lower = lower // cells_per_meter * cells_per_meter
        upper = -(-upper // cells_per_meter) * cells_per_meter
        updated = np.zeros(tuple((upper - lower)[::-1]), dtype=np.int8)
        if self.evidence.size:
            x, y = self.origin - lower
            width, height = size
            updated[y:y + height, x:x + width] = self.evidence
        self.evidence = updated
        self.origin = lower
        return True

    def observe(self, scan, pose, lidar_x):
        x, y, yaw = pose
        source = np.array([x + lidar_x * math.cos(yaw), y + lidar_x * math.sin(yaw)])
        ranges = np.asarray(scan.ranges)
        limit = min(scan.range_max, MAX_MAPPING_RANGE)
        # Webots также выдаёт inf для отражений ближе минимальной дальности.
        valid = np.isfinite(ranges) & (ranges >= scan.range_min)
        if not np.any(valid):
            return False

        distances = np.minimum(ranges[valid], limit)
        hits = ranges[valid] < limit
        angles = yaw + scan.angle_min + np.flatnonzero(valid) * scan.angle_increment
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        endpoints = source + distances[:, None] * directions
        self.cover(np.minimum(source, endpoints.min(axis=0)), np.maximum(source, endpoints.max(axis=0)))

        # Клетки между лидаром и отражением свободны. За отражением сведений нет.
        samples = np.arange(0.0, limit, RESOLUTION / 2)
        rays = source + directions[:, None, :] * samples[None, :, None]
        free = self._indices(rays[samples < distances[:, None] - hits[:, None] * (RESOLUTION / 2)])
        occupied = np.unique(self._indices(endpoints[hits]))
        free = np.setdiff1d(free, occupied)
        evidence = self.evidence.ravel()
        evidence[free] = np.maximum(evidence[free] - 2, -6)
        # Однократный дальний блик не закрепляем на карте. Локальная
        # карта стоимости Nav2 получает исходные сканы без этой задержки.
        evidence[occupied] = np.minimum(evidence[occupied] + 3, 10)
        return True

    def _indices(self, points):
        columns, rows = (np.floor(points / RESOLUTION).astype(int) - self.origin).T
        return rows * self.evidence.shape[1] + columns

    def message(self, stamp):
        grid = OccupancyGrid()
        grid.header.frame_id = 'map'
        grid.header.stamp = stamp
        grid.info.resolution = RESOLUTION
        grid.info.height, grid.info.width = self.evidence.shape
        grid.info.origin.position.x, grid.info.origin.position.y = map(float, self.origin * RESOLUTION)
        grid.info.origin.orientation.w = 1.0
        cells = np.full(self.evidence.shape, -1, dtype=np.int8)
        cells[self.evidence < 0] = 0
        cells[self.evidence >= OCCUPIED_EVIDENCE] = 100
        grid.data = array('b', cells.tobytes())
        return grid

    def delivery_parking_y(self, x, y):
        """Выбирает парковку по уже измеренным препятствиям вдоль кромки стола."""
        radius = 0.39  # радиус глобальной карты с запасом на дискретизацию
        # Столешница шириной 0.60 м. Сохраняем запас до боковой кромки.
        for offset in sorted(range(-5, 6), key=abs):
            candidate = y + offset * RESOLUTION
            if self._clearance(x, candidate, radius):
                return candidate
        raise RuntimeError(f'Нет свободной парковки около ({x:.2f}, {y:.2f})')

    def _clearance(self, x, y, radius):
        point = np.array([x, y])
        size = np.array(self.evidence.shape[::-1])
        c0, r0 = np.clip(np.floor((point - radius) / RESOLUTION).astype(int) - self.origin, 0, size)
        c1, r1 = np.clip(np.ceil((point + radius) / RESOLUTION).astype(int) - self.origin, 0, size)
        rows, columns = np.nonzero(self.evidence[r0:r1, c0:c1] >= OCCUPIED_EVIDENCE)
        dx = (self.origin[0] + c0 + columns + 0.5) * RESOLUTION - x
        dy = (self.origin[1] + r0 + rows + 0.5) * RESOLUTION - y
        return np.all(dx * dx + dy * dy > radius * radius)
