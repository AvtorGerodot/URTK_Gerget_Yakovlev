"""Карта занятости по неподвижной геометрии учебной сцены Webots."""

import math

import numpy as np
from nav_msgs.msg import OccupancyGrid


RESOLUTION = 0.025
STATIC_BOXES = (
    'ROOM_WALL_LEFT', 'ROOM_WALL_RIGHT', 'PICKUP_TABLE',
    'DELIVERY_TABLE_1', 'DELIVERY_TABLE_2', 'DELIVERY_TABLE_3',
    'OBSTACLE_1', 'OBSTACLE_4', 'OBSTACLE_5', 'OBSTACLE_6',
)
STATIC_CYLINDERS = ('OBSTACLE_2', 'OBSTACLE_3')


def scene_node(robot, name):
    node = robot.getFromDef(name)
    if node is None:
        raise RuntimeError(f'Для навигации нужен узел {name} в сцене Webots')
    return node


def build_map(robot):
    arena = scene_node(robot, 'NAV_ARENA')
    size_x, size_y = arena.getField('floorSize').getSFVec2f()
    width, height = math.ceil(size_x / RESOLUTION), math.ceil(size_y / RESOLUTION)
    origin_x, origin_y = -size_x / 2, -size_y / 2
    x = origin_x + (np.arange(width)[None, :] + 0.5) * RESOLUTION
    y = origin_y + (np.arange(height)[:, None] + 0.5) * RESOLUTION
    occupied = np.zeros((height, width), dtype=bool)
    occupied[[0, -1], :] = True
    occupied[:, [0, -1]] = True

    # Половина диагонали ячейки сохраняет тонкие границы при растеризации.
    padding = RESOLUTION / math.sqrt(2)
    for name in STATIC_BOXES:
        node = scene_node(robot, name)
        size = node.getField('size')
        if size is None:
            box = node.getField('boundingObject').getSFNode()
            size = box.getField('size')
        sx, sy, _ = size.getSFVec3f()
        px, py, _ = node.getPosition()
        orientation = node.getOrientation()
        cos_yaw, sin_yaw = orientation[0], orientation[3]
        dx, dy = x - px, y - py
        local_x = cos_yaw * dx + sin_yaw * dy
        local_y = -sin_yaw * dx + cos_yaw * dy
        occupied |= (abs(local_x) <= sx / 2 + padding) & (abs(local_y) <= sy / 2 + padding)

    for name in STATIC_CYLINDERS:
        node = scene_node(robot, name)
        cylinder = node.getField('boundingObject').getSFNode()
        radius = cylinder.getField('radius').getSFFloat()
        px, py, _ = node.getPosition()
        occupied |= (x - px) ** 2 + (y - py) ** 2 <= (radius + padding) ** 2

    grid = OccupancyGrid()
    grid.header.frame_id = 'map'
    grid.info.resolution = RESOLUTION
    grid.info.width = width
    grid.info.height = height
    grid.info.origin.position.x = origin_x
    grid.info.origin.position.y = origin_y
    grid.info.origin.orientation.w = 1.0
    grid.data = (occupied.astype(np.int8) * 100).ravel().tolist()
    return grid


def delivery_parking_y(grid, x, y):
    """Выбирает ближайшую свободную парковку вдоль передней кромки стола."""
    radius = 0.38  # радиус глобальной карты с запасом на дискретизацию
    info = grid.info
    cells = np.asarray(grid.data).reshape(info.height, info.width)
    origin = info.origin.position
    c0 = math.floor((x - radius - origin.x) / RESOLUTION)
    c1 = math.floor((x + radius - origin.x) / RESOLUTION)
    dx = origin.x + (np.arange(c0, c1 + 1)[None, :] + 0.5) * RESOLUTION - x

    # Остаёмся вдоль столешницы шириной 0.60 м с запасом до боковой кромки.
    for offset in sorted(range(-8, 9), key=abs):
        candidate = y + offset * RESOLUTION
        r0 = math.floor((candidate - radius - origin.y) / RESOLUTION)
        r1 = math.floor((candidate + radius - origin.y) / RESOLUTION)
        if not (0 <= r0 <= r1 < info.height and 0 <= c0 <= c1 < info.width):
            continue
        dy = origin.y + (np.arange(r0, r1 + 1)[:, None] + 0.5) * RESOLUTION - candidate
        disk = dx * dx + dy * dy <= radius * radius
        if not np.any(cells[r0:r1 + 1, c0:c1 + 1][disk]):
            return candidate

    raise RuntimeError(f'Нет свободной позы перед столом доставки около ({x:.2f}, {y:.2f})')
