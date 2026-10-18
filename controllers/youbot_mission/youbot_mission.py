# -*- coding: utf-8 -*-
"""
Контроллер youBot: физический захват и проверка QR-камеры.

Режимы:
    grasp_cycle — одна коробка:
                  подъезд, зажим, подъём, удержание,
                  опускание, раскрытие, отход схвата вверх.

    docking     — парковки у трёх коробок с возвратом домой.

    vision      — подъезд к выбранной коробке и чтение
                  настоящего QR из изображения камеры.

Особенности:
    - используется существующий navigation_lidar.py;
    - карта препятствий известна через Supervisor;
    - нет SLAM/Nav2;
    - нет телепортации коробок;
    - нет чтения QR из description;
    - автомат миссии supervisor_youbot.json здесь не используется;
    - полноценного планировщика столкновений руки пока нет.

Ориентацию камеры этот файл не изменяет.
"""

import csv
import heapq
import json
import math
import os
import re
import sys
import traceback

import numpy as np
from controller import Supervisor


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))

sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from navigation_lidar import YoubotNavigator, wrap_angle


# ==================== Настройки ====================

MODE = 'grasp_cycle'
TEST_BOX_DEF = 'BOX_QR_1'

BOX_DEFS = [
    'BOX_QR_1',
    'BOX_QR_2',
    'BOX_QR_3',
]

STATIC_DEFS = [
    'ROOM_WALL_LEFT',
    'ROOM_WALL_RIGHT',
    'PICKUP_TABLE',
    'DELIVERY_TABLE_1',
    'DELIVERY_TABLE_2',
    'DELIVERY_TABLE_3',
    'OBSTACLE_1',
    'OBSTACLE_2',
    'OBSTACLE_3',
    'OBSTACLE_4',
    'OBSTACLE_5',
    'OBSTACLE_6',
]

HOME_POSE = (-4.0, 0.0, 0.0)
ARENA = (-5.0, 5.0, -4.0, 4.0)

PICKUP_REFERENCE_X = -3.1617993065023757
PICKUP_Y_OFFSET = 0.0

ROBOT_HALF_X = 0.31
ROBOT_HALF_Y = 0.23
SAFETY_MARGIN = 0.04

MAX_YAW_ERROR = 0.08

FOOTPRINT_X = (
    ROBOT_HALF_X
    + ROBOT_HALF_Y * math.sin(MAX_YAW_ERROR)
    + SAFETY_MARGIN
)

FOOTPRINT_Y = (
    ROBOT_HALF_Y
    + ROBOT_HALF_X * math.sin(MAX_YAW_ERROR)
    + SAFETY_MARGIN
)

GRID_STEP = 0.05
SEGMENT_STEP = 0.015

V_MAX = 0.25
W_MAX = 0.20

POSITION_GAIN = 1.0
YAW_GAIN = 1.5

WAYPOINT_TOL = 0.025
FINAL_TOL = 0.025

PICKUP_POSITION_TOL = 0.003
PICKUP_YAW_TOL = 0.01

PRECISION_ZONE = 0.15
PRECISION_SPEED = 0.04

NAV_TIMEOUT = 240.0
NO_PROGRESS_TIMEOUT = 8.0

ARM_TIMEOUT = 20.0
ARM_TOL = 0.025
ARM_SPEED = 0.30

GRIPPER_OPEN = 0.025
GRIPPER_CLOSED = 0.0
GRIPPER_SPEED = 0.01
GRIPPER_SETTLE_TIME = 2.5

LIFT_HEIGHT = 0.03
LIFT_SPEED = 0.008
LIFT_TIMEOUT = 25.0

TCP_TOL = 0.002
SLIP_LIMIT = 0.012
HOLD_TIME = 2.0

CART_POSITION_GAIN = 1.5
CART_ORIENTATION_GAIN = 1.0
CART_ORIENTATION_WEIGHT = 0.15
CART_DAMPING = 0.02

CART_JOINT_SPEED = 0.12

# Максимальный разрыв между заданными и измеренными углами.
CART_COMMAND_LEAD = 0.04
CART_TRACKING_LIMIT = 0.08

CART_PROGRESS_TIMEOUT = 6.0
CART_PROGRESS_EPS = 0.0005

MAX_BASE_DRIFT = 0.01
MAX_BASE_YAW_DRIFT = 0.02

ARM_POSES = {
    'stow_empty': (
        0.0,
        1.57,
        -2.635,
        1.78,
        0.0,
    ),

    'pickup': (
        0.0,
        0.040797414469927594,
        -1.7454527424200765,
        -0.27000059369498075,
        0.0,
    ),
}

LOGDIR = os.path.join(ROOT, 'logs')
LOG_PATH = os.path.join(LOGDIR, 'physical_grasp_log.csv')

os.makedirs(LOGDIR, exist_ok=True)


# ==================== Устройства ====================

R = Supervisor()

DT = int(R.getBasicTimeStep())
STEP_SECONDS = DT / 1000.0

nav = YoubotNavigator(R, DT)


def required_device(name):
    device = R.getDevice(name)

    if device is None:
        raise RuntimeError(f'Не найдено устройство: {name}')

    return device


arm_m = [
    required_device(f'arm{i}')
    for i in range(1, 6)
]

arm_s = [
    required_device(f'arm{i}sensor')
    for i in range(1, 6)
]

fing_m = [
    required_device('finger::left'),
    required_device('finger::right'),
]

for sensor in arm_s:
    sensor.enable(DT)

for motor in arm_m:
    motor.setVelocity(
        min(ARM_SPEED, motor.getMaxVelocity())
    )

finger_sensors = []

for motor in fing_m:
    motor.setVelocity(
        min(GRIPPER_SPEED, motor.getMaxVelocity())
    )

    motor.enableForceFeedback(DT)

    sensor = motor.getPositionSensor()

    if sensor is None:
        raise RuntimeError(
            f'Нет PositionSensor у {motor.getName()}'
        )

    sensor.enable(DT)
    finger_sensors.append(sensor)

# Камера не включается при создании контроллера.
# Она будет запрошена только в режиме vision.
cam = None

phase = 'INIT'
rows = []
world = None


# ==================== Общие функции ====================

def log(kind, name, info=''):
    row = [
        round(R.getTime(), 3),
        phase,
        kind,
        name,
        info,
    ]

    rows.append(row)

    print(
        f'{row[0]:8.3f} '
        f'{phase:<12} '
        f'{kind:<8} '
        f'{name:<16} '
        f'{info}',
        flush=True,
    )


def set_phase(value):
    global phase

    phase = value
    log('STATE', 'enter')


def save_log():
    with open(
        LOG_PATH,
        'w',
        newline='',
        encoding='utf-8',
    ) as fh:
        writer = csv.writer(fh)

        writer.writerow([
            't',
            'phase',
            'kind',
            'name',
            'info',
        ])

        writer.writerows(rows)


def step():
    if R.step(DT) == -1:
        raise SystemExit


def pause(seconds):
    end = R.getTime() + seconds

    while R.getTime() < end:
        step()


def pause_simulation():
    nav.stop()
    save_log()

    R.simulationSetMode(R.SIMULATION_MODE_PAUSE)

    # Отправляем запрос паузы без ожидания следующего
    # положительного шага времени.
    R.step(0)


def node_by_def(name):
    node = R.getFromDef(name)

    if node is None:
        raise RuntimeError(
            f'В мире отсутствует DEF {name}'
        )

    return node


def measured_arm():
    values = np.array(
        [sensor.getValue() for sensor in arm_s],
        dtype=float,
    )

    if not np.all(np.isfinite(values)):
        raise RuntimeError(
            'Некорректные показания датчиков руки'
        )

    return values


def arm_limits():
    lower = []
    upper = []

    for motor in arm_m:
        low = motor.getMinPosition()
        high = motor.getMaxPosition()

        if low < high:
            lower.append(low)
            upper.append(high)
        else:
            lower.append(-np.inf)
            upper.append(np.inf)

    return (
        np.array(lower, dtype=float),
        np.array(upper, dtype=float),
    )


def set_arm(values):
    values = np.asarray(values, dtype=float)

    if values.shape != (5,):
        raise ValueError(
            f'Ожидалось 5 углов, получено: {values}'
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            f'Некорректные цели руки: {values}'
        )

    lower, upper = arm_limits()

    if np.any(values < lower) or np.any(values > upper):
        raise RuntimeError(
            f'Цель руки выходит за пределы: '
            f'{values.tolist()}'
        )

    for motor, value in zip(arm_m, values):
        motor.setPosition(float(value))


def hold_arm():
    try:
        set_arm(measured_arm())
    except Exception:
        pass


def wait_arm(values):
    values = np.asarray(values, dtype=float)

    started = R.getTime()
    stable_since = None

    while True:
        q = measured_arm()
        error = float(np.max(np.abs(q - values)))

        if error < ARM_TOL:
            if stable_since is None:
                stable_since = R.getTime()

            if R.getTime() - stable_since >= 0.3:
                log(
                    'ARM',
                    'settled',
                    f'q={q.tolist()}; '
                    f'max_error={error:.5f}',
                )

                return

        else:
            stable_since = None

        if R.getTime() - started > ARM_TIMEOUT:
            hold_arm()

            raise TimeoutError(
                f'Arm timeout: '
                f'target={values.tolist()}; '
                f'measured={q.tolist()}'
            )

        step()


def move_arm(pose_name):
    nav.stop()

    for motor in arm_m:
        motor.setVelocity(
            min(ARM_SPEED, motor.getMaxVelocity())
        )

    values = ARM_POSES[pose_name]

    log('ARM', 'move', pose_name)

    set_arm(values)
    wait_arm(values)


def set_gripper(opened):
    target = (
        GRIPPER_OPEN
        if opened
        else GRIPPER_CLOSED
    )

    for motor in fing_m:
        motor.setPosition(target)


def initialize_arm():
    nav.stop()
    set_gripper(True)
    move_arm('stow_empty')


def rotation(node):
    matrix = np.asarray(
        node.getOrientation(),
        dtype=float,
    ).reshape(3, 3)

    if not np.all(np.isfinite(matrix)):
        raise RuntimeError(
            'Некорректная матрица ориентации'
        )

    return matrix


def base_pose_array():
    pose = np.asarray(
        nav.get_pose(),
        dtype=float,
    )

    if pose.shape != (3,) or not np.all(np.isfinite(pose)):
        raise RuntimeError(
            f'Некорректная поза базы: {pose}'
        )

    return pose


def check_base_drift(reference):
    current = base_pose_array()

    distance = np.linalg.norm(
        current[:2] - reference[:2]
    )

    yaw_change = abs(
        wrap_angle(current[2] - reference[2])
    )

    if (
        distance > MAX_BASE_DRIFT
        or yaw_change > MAX_BASE_YAW_DRIFT
    ):
        raise RuntimeError(
            f'База сместилась при работе руки: '
            f'distance={distance:.4f}; '
            f'dyaw={yaw_change:.4f}'
        )


# ==================== Геометрия базы ====================

def world_rectangle(node):
    size_field = node.getField('size')

    if size_field is not None:
        size = size_field.getSFVec3f()

        half_x = size[0] / 2.0
        half_y = size[1] / 2.0

    else:
        field = node.getField('boundingObject')

        if field is None:
            raise RuntimeError(
                f'Нет boundingObject у '
                f'{node.getTypeName()}'
            )

        geometry = field.getSFNode()

        if geometry is None:
            raise RuntimeError(
                'Пустой boundingObject'
            )

        kind = geometry.getTypeName()

        if kind == 'Box':
            size = geometry.getField(
                'size'
            ).getSFVec3f()

            half_x = size[0] / 2.0
            half_y = size[1] / 2.0

        elif kind == 'Cylinder':
            radius = geometry.getField(
                'radius'
            ).getSFFloat()

            half_x = radius
            half_y = radius

        else:
            raise RuntimeError(
                f'Неподдерживаемый boundingObject: '
                f'{kind}'
            )

    position = node.getPosition()
    matrix = rotation(node)

    extent_x = (
        abs(matrix[0, 0]) * half_x
        + abs(matrix[0, 1]) * half_y
    )

    extent_y = (
        abs(matrix[1, 0]) * half_x
        + abs(matrix[1, 1]) * half_y
    )

    return (
        position[0] - extent_x,
        position[0] + extent_x,
        position[1] - extent_y,
        position[1] + extent_y,
    )


class KnownWorld:
    def __init__(self):
        self.rectangles = []
        self.refresh()

    def refresh(self):
        self.rectangles = [
            world_rectangle(node_by_def(name))
            for name in STATIC_DEFS
        ]

    def free(self, x, y):
        xmin, xmax, ymin, ymax = ARENA

        if not (
            xmin + FOOTPRINT_X < x < xmax - FOOTPRINT_X
            and ymin + FOOTPRINT_Y < y < ymax - FOOTPRINT_Y
        ):
            return False

        for left, right, bottom, top in self.rectangles:
            if (
                left - FOOTPRINT_X <= x <= right + FOOTPRINT_X
                and bottom - FOOTPRINT_Y <= y <= top + FOOTPRINT_Y
            ):
                return False

        return True

    def segment_free(self, start, end):
        distance = math.hypot(
            end[0] - start[0],
            end[1] - start[1],
        )

        count = max(
            1,
            math.ceil(distance / SEGMENT_STEP),
        )

        for i in range(count + 1):
            alpha = i / count

            x = start[0] + alpha * (
                end[0] - start[0]
            )

            y = start[1] + alpha * (
                end[1] - start[1]
            )

            if not self.free(x, y):
                return False

        return True

    def plan(self, start, goal):
        if not self.free(*start):
            raise RuntimeError(
                f'Старт внутри защитной области: {start}'
            )

        if not self.free(*goal):
            raise RuntimeError(
                f'Цель внутри защитной области: {goal}'
            )

        if self.segment_free(start, goal):
            return [goal]

        xmin, _, ymin, _ = ARENA

        def point(cell):
            return (
                xmin + cell[0] * GRID_STEP,
                ymin + cell[1] * GRID_STEP,
            )

        def nearest(position):
            cx = round(
                (position[0] - xmin) / GRID_STEP
            )

            cy = round(
                (position[1] - ymin) / GRID_STEP
            )

            candidates = []

            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    cell = (
                        cx + dx,
                        cy + dy,
                    )

                    p = point(cell)

                    if (
                        self.free(*p)
                        and self.segment_free(position, p)
                    ):
                        distance = math.hypot(
                            p[0] - position[0],
                            p[1] - position[1],
                        )

                        candidates.append(
                            (distance, cell)
                        )

            if not candidates:
                raise RuntimeError(
                    f'Нет соединения с сеткой: {position}'
                )

            return min(candidates)[1]

        source = nearest(start)
        target = nearest(goal)

        queue = [(0.0, source)]

        costs = {source: 0.0}
        parents = {}
        closed = set()

        directions = [
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        ]

        while queue:
            _, current = heapq.heappop(queue)

            if current in closed:
                continue

            if current == target:
                cells = [current]

                while cells[-1] != source:
                    cells.append(
                        parents[cells[-1]]
                    )

                cells.reverse()

                raw = (
                    [start]
                    + [point(cell) for cell in cells]
                    + [goal]
                )

                route = []
                i = 0

                while i < len(raw) - 1:
                    j = len(raw) - 1

                    while (
                        j > i + 1
                        and not self.segment_free(
                            raw[i],
                            raw[j],
                        )
                    ):
                        j -= 1

                    route.append(raw[j])
                    i = j

                return route

            closed.add(current)

            for dx, dy in directions:
                neighbor = (
                    current[0] + dx,
                    current[1] + dy,
                )

                if not self.free(*point(neighbor)):
                    continue

                if not self.segment_free(
                    point(current),
                    point(neighbor),
                ):
                    continue

                new_cost = (
                    costs[current]
                    + math.hypot(dx, dy)
                )

                if new_cost >= costs.get(
                    neighbor,
                    float('inf'),
                ):
                    continue

                costs[neighbor] = new_cost
                parents[neighbor] = current

                heuristic = math.hypot(
                    target[0] - neighbor[0],
                    target[1] - neighbor[1],
                )

                heapq.heappush(
                    queue,
                    (
                        new_cost + heuristic,
                        neighbor,
                    ),
                )

        raise RuntimeError(
            f'Не найден маршрут: {start} -> {goal}'
        )


def pickup_pose(box):
    left, _, _, _ = world_rectangle(
        node_by_def('PICKUP_TABLE')
    )

    safe_x = left - FOOTPRINT_X - 0.03

    x = min(
        PICKUP_REFERENCE_X,
        safe_x,
    )

    y = (
        box.getPosition()[1]
        + PICKUP_Y_OFFSET
    )

    return x, y, 0.0


def navigate(goal, precise=False):
    if abs(wrap_angle(goal[2])) > 0.001:
        raise ValueError(
            'Эта версия навигации рассчитана на yaw=0'
        )

    nav.stop()
    world.refresh()

    x, y, _ = base_pose_array()

    route = world.plan(
        (x, y),
        goal[:2],
    )

    log('PLAN', 'route', repr(route))

    started = R.getTime()
    next_debug = started
    next_refresh = started

    for index, waypoint in enumerate(route):
        final = index == len(route) - 1

        tolerance = (
            PICKUP_POSITION_TOL
            if final and precise
            else FINAL_TOL if final
            else WAYPOINT_TOL
        )

        best_error = float('inf')
        last_progress = R.getTime()

        while True:
            x, y, yaw = base_pose_array()
            now = R.getTime()

            yaw_error = wrap_angle(-yaw)

            if abs(yaw_error) > MAX_YAW_ERROR:
                raise RuntimeError(
                    f'Недопустимый yaw базы: {yaw:.4f}'
                )

            dx = waypoint[0] - x
            dy = waypoint[1] - y

            distance = math.hypot(dx, dy)

            progress_error = (
                distance
                + 0.1 * abs(yaw_error)
            )

            if progress_error < best_error - 0.001:
                best_error = progress_error
                last_progress = now

            if now - last_progress > NO_PROGRESS_TIMEOUT:
                raise RuntimeError(
                    f'База не продвигается: '
                    f'pose={(x, y, yaw)}; '
                    f'waypoint={waypoint}'
                )

            if now - started > NAV_TIMEOUT:
                raise TimeoutError(
                    'Превышено время навигации'
                )

            if now >= next_refresh:
                world.refresh()
                next_refresh = now + 0.2

            if not world.free(x, y):
                raise RuntimeError(
                    'База вошла в защитную область '
                    'препятствия'
                )

            position_ok = distance <= tolerance

            yaw_ok = (
                not final
                or abs(yaw_error) <= PICKUP_YAW_TOL
            )

            if position_ok and yaw_ok:
                nav.stop()
                break

            if not world.segment_free(
                (x, y),
                waypoint,
            ):
                raise RuntimeError(
                    'Маршрут стал небезопасным'
                )

            if position_ok:
                vx_world = 0.0
                vy_world = 0.0

            else:
                speed_limit = V_MAX

                if (
                    final
                    and precise
                    and distance < PRECISION_ZONE
                ):
                    speed_limit = PRECISION_SPEED

                speed = min(
                    speed_limit,
                    POSITION_GAIN * distance,
                )

                vx_world = speed * dx / distance
                vy_world = speed * dy / distance

            vx_robot = (
                vx_world * math.cos(yaw)
                + vy_world * math.sin(yaw)
            )

            vy_robot = (
                -vx_world * math.sin(yaw)
                + vy_world * math.cos(yaw)
            )

            omega = max(
                -W_MAX,
                min(
                    W_MAX,
                    YAW_GAIN * yaw_error,
                ),
            )

            if now >= next_debug:
                log(
                    'NAV',
                    'tracking',
                    f'pose=({x:.4f},{y:.4f},{yaw:.4f}); '
                    f'dist={distance:.4f}; '
                    f'cmd=({vx_robot:.3f},'
                    f'{vy_robot:.3f},{omega:.3f})',
                )

                next_debug = now + 0.5

            nav.set_wheels(
                vx_robot,
                vy_robot,
                omega,
            )

            step()

    nav.stop()
    pause(0.2)

    x, y, yaw = base_pose_array()

    final_error = math.hypot(
        goal[0] - x,
        goal[1] - y,
    )

    if precise and (
        final_error > PICKUP_POSITION_TOL
        or abs(wrap_angle(-yaw)) > PICKUP_YAW_TOL
    ):
        raise RuntimeError(
            f'Неточная остановка: '
            f'position_error={final_error:.5f}; '
            f'yaw={yaw:.5f}'
        )

    log(
        'NAV',
        'arrived',
        f'pose={(x, y, yaw)}; '
        f'error={final_error:.5f}',
    )


# ==================== Кинематика ====================

def find_motor_joint(motor, expected_type):
    # В Python-обёртке Webots тег устройства хранится в _tag.
    # Это внутренний атрибут, поэтому проверяем его явно.
    tag = getattr(motor, '_tag', None)

    if tag is None:
        raise RuntimeError(
            f'Не удалось получить тег {motor.getName()}. '
            f'Класс устройства: {type(motor).__name__}. '
            'Нужно проверить установленную Python-обёртку Webots.'
        )

    node = R.getFromDevice(tag)
    visited = []

    for _ in range(12):
        if node is None:
            break

        node_type = node.getTypeName()
        visited.append(node_type)

        if node_type == expected_type:
            log(
                'KIN',
                'joint_found',
                f'device={motor.getName()}; '
                f'chain={visited}',
            )
            return node

        node = node.getParentNode()

    raise RuntimeError(
        f'Не найден {expected_type} для '
        f'{motor.getName()}; tag={tag}; '
        f'цепочка родителей={visited}. '
        'Нужна проверка доступа к внутренней структуре PROTO.'
    )


class ArmGeometry:
    def __init__(self):
        self.joints = []
        self.fingers = []

        for motor in arm_m:
            joint = find_motor_joint(
                motor,
                'HingeJoint',
            )

            parameters_field = joint.getField(
                'jointParameters'
            )

            if parameters_field is None:
                raise RuntimeError(
                    f'Нет jointParameters у '
                    f'{motor.getName()}'
                )

            parameters = parameters_field.getSFNode()

            if parameters is None:
                raise RuntimeError(
                    f'Пустой jointParameters у '
                    f'{motor.getName()}'
                )

            parent = joint.getParentNode()

            if parent is None:
                raise RuntimeError(
                    f'Нет родителя сустава '
                    f'{motor.getName()}'
                )

            parent_type = parent.getTypeName()

            # Не перескакиваем через Pose/Transform:
            # их преобразования нужно учитывать отдельно.
            if parent_type not in ('Solid', 'Robot'):
                raise RuntimeError(
                    f'Неожиданный родитель '
                    f'{motor.getName()}: {parent_type}. '
                    'Для этой структуры требуется '
                    'адаптация кинематики.'
                )

            axis_field = parameters.getField('axis')
            anchor_field = parameters.getField('anchor')

            if axis_field is None or anchor_field is None:
                raise RuntimeError(
                    f'Нет axis/anchor у '
                    f'{motor.getName()}'
                )

            axis = np.asarray(
                axis_field.getSFVec3f(),
                dtype=float,
            )

            anchor = np.asarray(
                anchor_field.getSFVec3f(),
                dtype=float,
            )

            length = np.linalg.norm(axis)

            if length < 1e-8:
                raise RuntimeError(
                    f'Нулевая ось у {motor.getName()}'
                )

            self.joints.append((
                parent,
                axis / length,
                anchor,
            ))

        for motor in fing_m:
            joint = find_motor_joint(
                motor,
                'SliderJoint',
            )

            endpoint_field = joint.getField(
                'endPoint'
            )

            if endpoint_field is None:
                raise RuntimeError(
                    f'Нет endPoint у {motor.getName()}'
                )

            endpoint = endpoint_field.getSFNode()

            if endpoint is None:
                raise RuntimeError(
                    f'Пустой endPoint у '
                    f'{motor.getName()}'
                )

            self.fingers.append(endpoint)

        position, matrix = self.pose()

        if not np.all(np.isfinite(position)):
            raise RuntimeError(
                'Некорректная рабочая точка схвата'
            )

        if abs(np.linalg.det(matrix) - 1.0) > 0.01:
            raise RuntimeError(
                'Некорректная ориентация схвата'
            )

        log(
            'KIN',
            'ready',
            f'joints={len(self.joints)}; '
            f'grip_reference={position.tolist()}',
        )

    def pose(self):
        # Опорная точка — середина начал Solid пальцев.
        # Это не калиброванный центр контактных площадок.
        positions = [
            np.asarray(
                node.getPosition(),
                dtype=float,
            )
            for node in self.fingers
        ]

        position = 0.5 * (
            positions[0] + positions[1]
        )

        matrix = rotation(self.fingers[0])

        return position, matrix

    def jacobian(self, point):
        jacobian = np.zeros(
            (6, 5),
            dtype=float,
        )

        for index, data in enumerate(self.joints):
            parent, axis_local, anchor_local = data

            parent_rotation = rotation(parent)

            parent_position = np.asarray(
                parent.getPosition(),
                dtype=float,
            )

            axis_world = (
                parent_rotation @ axis_local
            )

            anchor_world = (
                parent_position
                + parent_rotation @ anchor_local
            )

            jacobian[:3, index] = np.cross(
                axis_world,
                point - anchor_world,
            )

            jacobian[3:, index] = axis_world

        return jacobian


def relative_box_position(box, geometry):
    position, matrix = geometry.pose()

    box_position = np.asarray(
        box.getPosition(),
        dtype=float,
    )

    return matrix.T @ (
        box_position - position
    )


def orientation_error(current, reference):
    result = np.zeros(3)

    for index in range(3):
        result += np.cross(
            current[:, index],
            reference[:, index],
        )

    return 0.5 * result


def cartesian_move(
    geometry,
    goal,
    reference_orientation,
    box=None,
    grasp_reference=None,
):
    nav.stop()

    goal = np.asarray(
        goal,
        dtype=float,
    )

    for motor in arm_m:
        motor.setVelocity(
            min(
                CART_JOINT_SPEED,
                motor.getMaxVelocity(),
            )
        )

    lower, upper = arm_limits()

    target_q = measured_arm().copy()
    base_reference = base_pose_array()

    started = R.getTime()
    next_debug = started

    stable_since = None
    last_progress = started
    best_distance = float('inf')

    while True:
        now = R.getTime()

        check_base_drift(base_reference)

        q = measured_arm()

        tracking_error = float(
            np.max(np.abs(target_q - q))
        )

        if tracking_error > CART_TRACKING_LIMIT:
            raise RuntimeError(
                'Рука не следует заданию: '
                f'joint_error={tracking_error:.4f}'
            )

        point, current_orientation = geometry.pose()

        position_error = goal - point
        distance = float(
            np.linalg.norm(position_error)
        )

        angle_error = orientation_error(
            current_orientation,
            reference_orientation,
        )

        angle_error_norm = float(
            np.linalg.norm(angle_error)
        )

        if angle_error_norm > 0.15:
            raise RuntimeError(
                'Слишком большое изменение '
                'ориентации схвата'
            )

        slip = None

        if box is not None and grasp_reference is not None:
            relative = relative_box_position(
                box,
                geometry,
            )

            slip = float(
                np.linalg.norm(
                    relative - grasp_reference
                )
            )

            if slip > SLIP_LIMIT:
                raise RuntimeError(
                    'Коробка смещается относительно '
                    f'схвата: {slip:.4f} м'
                )

        position_ok = distance < TCP_TOL
        orientation_ok = angle_error_norm < 0.03

        if position_ok and orientation_ok:
            if stable_since is None:
                stable_since = now

            if now - stable_since >= 0.3:
                hold_arm()

                log(
                    'CART',
                    'arrived',
                    f'error={distance:.4f}; '
                    f'orientation_error='
                    f'{angle_error_norm:.4f}',
                )

                return

        else:
            stable_since = None

        if distance < best_distance - CART_PROGRESS_EPS:
            best_distance = distance
            last_progress = now

        if (
            not position_ok
            and now - last_progress > CART_PROGRESS_TIMEOUT
        ):
            raise RuntimeError(
                'Нет прогресса декартова движения: '
                f'error={distance:.4f} м. '
                'Возможны контакт, ограничение '
                'сустава или проблема кинематики.'
            )

        if now - started > LIFT_TIMEOUT:
            raise TimeoutError(
                'Cartesian timeout: '
                f'position_error='
                f'{position_error.tolist()}; '
                f'orientation_error='
                f'{angle_error_norm:.4f}'
            )

        velocity = (
            CART_POSITION_GAIN * position_error
        )

        speed = np.linalg.norm(velocity)

        if speed > LIFT_SPEED:
            velocity *= LIFT_SPEED / speed

        angular_velocity = (
            CART_ORIENTATION_GAIN * angle_error
        )

        jacobian = geometry.jacobian(point)

        weighted = jacobian.copy()
        weighted[3:, :] *= CART_ORIENTATION_WEIGHT

        desired = np.concatenate((
            velocity,
            CART_ORIENTATION_WEIGHT * angular_velocity,
        ))

        regularized = (
            weighted @ weighted.T
            + CART_DAMPING ** 2 * np.eye(6)
        )

        dq = (
            weighted.T
            @ np.linalg.solve(
                regularized,
                desired,
            )
        )

        largest = float(
            np.max(np.abs(dq))
        )

        if largest > CART_JOINT_SPEED:
            dq *= CART_JOINT_SPEED / largest

        # Интегрируем задание, но не позволяем ему
        # далеко уйти от измеренного положения.
        target_q = (
            target_q
            + dq * STEP_SECONDS
        )

        target_q = np.clip(
            target_q,
            q - CART_COMMAND_LEAD,
            q + CART_COMMAND_LEAD,
        )

        if (
            np.any(target_q < lower)
            or np.any(target_q > upper)
        ):
            raise RuntimeError(
                'Декартово движение требует выхода '
                'за пределы суставов'
            )

        set_arm(target_q)

        if now >= next_debug:
            log(
                'CART',
                'tracking',
                f'position={point.tolist()}; '
                f'error={distance:.4f}; '
                f'joint_error={tracking_error:.4f}; '
                f'slip={slip}',
            )

            next_debug = now + 0.5

        step()


# ==================== Камера и QR ====================

def parse_target(text):
    text = text.strip()

    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        value = None

    if isinstance(value, dict):
        value = value.get('target')

    if isinstance(value, (list, tuple)) and len(value) == 3:
        result = tuple(
            float(item)
            for item in value
        )

    else:
        match = re.fullmatch(
            r'target\s*:\s*'
            r'([-+0-9.eE]+)\s*,\s*'
            r'([-+0-9.eE]+)\s*,\s*'
            r'([-+0-9.eE]+)',
            text,
        )

        if match is None:
            raise ValueError(
                f'Неизвестный формат QR: {text!r}'
            )

        result = tuple(
            float(item)
            for item in match.groups()
        )

    if not all(
        math.isfinite(item)
        for item in result
    ):
        raise ValueError(
            'QR содержит некорректные координаты'
        )

    if not (
        ARENA[0] < result[0] < ARENA[1]
        and ARENA[2] < result[1] < ARENA[3]
        and 0.0 < result[2] < 1.0
    ):
        raise ValueError(
            f'QR target вне допустимого диапазона: '
            f'{result}'
        )

    return result


def read_camera_qr(timeout=8.0):
    global cam

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            'Для vision установите opencv-python '
            'в Python, используемый Webots'
        ) from exc

    cam = required_device('qr_camera')

    camera_period = DT * max(
        1,
        math.ceil(100.0 / DT),
    )

    cam.enable(camera_period)

    detector = cv2.QRCodeDetector()

    started = R.getTime()
    next_decode = started
    next_save = started

    try:
        while R.getTime() - started < timeout:
            step()

            now = R.getTime()

            if now < next_decode:
                continue

            next_decode = (
                now + camera_period / 1000.0
            )

            raw = cam.getImage()

            if raw is None:
                continue

            bgra = np.frombuffer(
                raw,
                dtype=np.uint8,
            ).reshape(
                cam.getHeight(),
                cam.getWidth(),
                4,
            )

            bgr = cv2.cvtColor(
                bgra,
                cv2.COLOR_BGRA2BGR,
            )

            gray = cv2.cvtColor(
                bgr,
                cv2.COLOR_BGR2GRAY,
            )

            text, _, _ = detector.detectAndDecode(
                gray
            )

            if not text:
                enlarged = cv2.resize(
                    gray,
                    None,
                    fx=2.0,
                    fy=2.0,
                    interpolation=cv2.INTER_CUBIC,
                )

                text, _, _ = detector.detectAndDecode(
                    enlarged
                )

            if now >= next_save:
                path = os.path.join(
                    LOGDIR,
                    'qr_camera_latest.png',
                )

                cv2.imwrite(path, bgr)
                next_save = now + 1.0

            if text:
                target = parse_target(text)

                log(
                    'VISION',
                    'qr_ok',
                    f'text={text!r}; '
                    f'target={target}',
                )

                return target

        raise RuntimeError(
            'QR не прочитан. Проверьте '
            'logs/qr_camera_latest.png. '
            'Чтение description не используется.'
        )

    finally:
        cam.disable()


# ==================== Физический тест ====================

def grasp_measure(box):
    fingers = [
        sensor.getValue()
        for sensor in finger_sensors
    ]

    forces = [
        motor.getForceFeedback()
        for motor in fing_m
    ]

    log(
        'GRASP',
        'measure',
        f'fingers={fingers}; '
        f'forces={forces}; '
        f'arm={measured_arm().tolist()}; '
        f'box={box.getPosition()}',
    )


def run_grasp_cycle(name):
    # Проверка API и структуры модели до движения.
    set_phase('CHECK_KIN')
    geometry = ArmGeometry()

    set_phase('APPROACH')
    initialize_arm()

    box = node_by_def(name)

    navigate(
        pickup_pose(box),
        precise=True,
    )

    set_phase('REACH')

    set_gripper(True)
    pause(0.5)

    move_arm('pickup')

    pause(0.5)
    hold_arm()
    pause(0.3)

    set_phase('CLOSE')

    base_reference = base_pose_array()

    box_before = np.asarray(
        box.getPosition(),
        dtype=float,
    )

    set_gripper(False)
    pause(GRIPPER_SETTLE_TIME)

    check_base_drift(base_reference)

    box_after = np.asarray(
        box.getPosition(),
        dtype=float,
    )

    horizontal_shift = float(
        np.linalg.norm(
            box_after[:2] - box_before[:2]
        )
    )

    if horizontal_shift > 0.01:
        raise RuntimeError(
            'Коробка вытолкнута при закрытии: '
            f'shift={horizontal_shift:.4f} м'
        )

    grasp_measure(box)

    finger_values = np.asarray(
        [
            sensor.getValue()
            for sensor in finger_sensors
        ],
        dtype=float,
    )

    if not np.all(np.isfinite(finger_values)):
        raise RuntimeError(
            'Некорректные показания пальцев'
        )

    if np.all(finger_values < 0.001):
        raise RuntimeError(
            'Пальцы почти полностью сомкнулись: '
            'возможен пустой захват'
        )

    start_point, start_orientation = geometry.pose()

    start_point = start_point.copy()
    start_orientation = start_orientation.copy()

    start_box = np.asarray(
        box.getPosition(),
        dtype=float,
    )

    grasp_reference = relative_box_position(
        box,
        geometry,
    )

    lift_goal = start_point + np.array([
        0.0,
        0.0,
        LIFT_HEIGHT,
    ])

    set_phase('LIFT')

    cartesian_move(
        geometry,
        lift_goal,
        start_orientation,
        box=box,
        grasp_reference=grasp_reference,
    )

    height_gain = (
        box.getPosition()[2] - start_box[2]
    )

    if height_gain < LIFT_HEIGHT - 0.01:
        raise RuntimeError(
            'Коробка не поднялась достаточно: '
            f'dz={height_gain:.4f} м'
        )

    set_phase('HOLD')

    started = R.getTime()

    while R.getTime() - started < HOLD_TIME:
        check_base_drift(base_reference)

        relative = relative_box_position(
            box,
            geometry,
        )

        slip = float(
            np.linalg.norm(
                relative - grasp_reference
            )
        )

        if slip > SLIP_LIMIT:
            raise RuntimeError(
                'Проскальзывание при удержании: '
                f'{slip:.4f} м'
            )

        if box.getPosition()[2] < start_box[2] + 0.015:
            raise RuntimeError(
                'Коробка опустилась во время удержания'
            )

        step()

    log(
        'GRASP',
        'lift_verified',
        f'box_dz='
        f'{box.getPosition()[2] - start_box[2]:.4f}',
    )

    set_phase('LOWER')

    cartesian_move(
        geometry,
        start_point,
        start_orientation,
        box=box,
        grasp_reference=grasp_reference,
    )

    set_phase('RELEASE')

    set_gripper(True)
    pause(1.5)

    final_box = np.asarray(
        box.getPosition(),
        dtype=float,
    )

    if abs(final_box[2] - start_box[2]) > 0.008:
        raise RuntimeError(
            'После раскрытия коробка не вернулась '
            'на ожидаемую высоту'
        )

    grasp_measure(box)

    set_phase('RETRACT')

    cartesian_move(
        geometry,
        lift_goal,
        start_orientation,
    )

    log(
        'TEST',
        'cycle_ok',
        f'{name}: подъём, удержание, '
        'опускание и раскрытие выполнены',
    )

    # Не переводим руку в непроверенную транспортную позу.
    set_phase('DONE')


# ==================== Остальные режимы ====================

def run_docking():
    initialize_arm()

    for name in BOX_DEFS:
        set_phase('DOCKING')

        box = node_by_def(name)

        navigate(
            pickup_pose(box),
            precise=True,
        )

        log(
            'TEST',
            'docking_ok',
            f'{name}; base={nav.get_pose()}',
        )

        pause(1.0)

        set_phase('HOME')
        navigate(HOME_POSE)

    set_phase('DONE')


def run_vision():
    initialize_arm()

    box = node_by_def(TEST_BOX_DEF)

    set_phase('VISION')

    navigate(
        pickup_pose(box),
        precise=True,
    )

    target = read_camera_qr()

    log(
        'TEST',
        'vision_ok',
        repr(target),
    )

    set_phase('DONE')


# ==================== Запуск ====================

def main():
    global world

    nav.stop()
    pause(0.2)

    world = KnownWorld()

    log(
        'CONFIG',
        'navigation',
        f'V_MAX={V_MAX}; '
        f'pickup_tol={PICKUP_POSITION_TOL}; '
        f'offset_y={PICKUP_Y_OFFSET}',
    )

    log(
        'CONFIG',
        'camera',
        'Камера отключена; включается только в vision',
    )

    if MODE == 'grasp_cycle':
        run_grasp_cycle(TEST_BOX_DEF)

    elif MODE == 'docking':
        run_docking()

    elif MODE == 'vision':
        run_vision()

    else:
        raise ValueError(
            f'Неизвестный MODE: {MODE}'
        )

    log(
        'TEST',
        'finished',
        'Тест завершён. Симуляция поставлена на паузу.',
    )

    pause_simulation()


if __name__ == '__main__':
    try:
        main()

    except Exception as exc:
        nav.stop()
        hold_arm()

        log(
            'ERROR',
            type(exc).__name__,
            str(exc),
        )

        traceback.print_exc()
        save_log()

        # Не раскрываем схват при ошибке:
        # коробка может находиться над столом.
        #
        # Один шаг отправляет команды остановки
        # базы и удержания измеренных углов.
        if R.step(DT) != -1:
            pause_simulation()

    finally:
        save_log()