# -*- coding: utf-8 -*-
"""Модуль навигации и обхода препятствий по Лидару для робота KUKA youBot."""
import math

# Координаты стены и дверного проёма между комнатой и внешней зоной
WALL_X = -1.0
DOOR_INSIDE_WP = (-1.55, 0.0, 0.0)
DOOR_OUTSIDE_WP = (-0.45, 0.0, 0.0)

V_MAX = 0.35          # м/с, максимальная линейная скорость
W_MAX = 0.9           # рад/с, максимальная угловая скорость
D_BLOCK = 0.42        # м, дистанция срабатывания события b_block по лидару


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class YoubotNavigator:
    def __init__(self, robot, dt):
        self.robot = robot
        self.dt = dt
        self.wheels = [robot.getDevice(f'wheel{i}') for i in range(1, 5)]
        for w in self.wheels:
            w.setPosition(float('inf'))
            w.setVelocity(0.0)

        self.gps = robot.getDevice('gps')
        self.gps.enable(dt)

        self.compass = robot.getDevice('compass')
        self.compass.enable(dt)

        self.lidar = robot.getDevice('lidar')
        self.lidar.enable(dt)

    def get_pose(self):
        """Возвращает (x, y, yaw) робота в мировой системе координат ENU."""
        pos = self.gps.getValues()
        c = self.compass.getValues()
        # В Webots ENU компас возвращает вектор севера; курс yaw вокруг оси Z:
        yaw = math.atan2(c[0], c[1])
        return pos[0], pos[1], yaw

    # def set_wheels(self, vx, vy, omega):
    #     """Кинематика колёс Mecanum для KUKA youBot (vx вперёд, vy влево, omega против ЧС)."""
    #     lx, ly, rw = 0.228, 0.158, 0.05
    #     k = (lx + ly) * omega
    #     speeds = (
    #         (vx - vy - k) / rw,
    #         (vx + vy + k) / rw,
    #         (vx + vy - k) / rw,
    #         (vx - vy + k) / rw,
    #     )
    #     for wheel, sp in zip(self.wheels, speeds):
    #         wheel.setVelocity(max(-14.0, min(14.0, sp)))

    def set_wheels(self, vx, vy, omega):
        lx, ly, rw = 0.228, 0.158, 0.05
        k = (lx + ly) * omega
        speeds = (
            (vx + vy + k) / rw,
            (vx - vy - k) / rw,
            (vx - vy + k) / rw,
            (vx + vy - k) / rw,
        )
        max_abs = max(14.0, *(abs(s) for s in speeds))
        scale = 14.0 / max_abs
        for wheel, speed in zip(self.wheels, speeds):
            wheel.setVelocity(speed * scale)

    def stop(self):
        self.set_wheels(0.0, 0.0, 0.0)

    def build_route(self, goal_pose):
        """Если старт и цель находятся по разные стороны стены комнаты (X = -1.0),
        добавляет промежуточные точки прохода через дверной проём."""
        x, y, _ = self.get_pose()
        gx, gy, gyaw = goal_pose
        waypoints = []

        if x < WALL_X - 0.15 and gx > WALL_X + 0.15:
            # Выезд из комнаты наружу
            waypoints.append((DOOR_INSIDE_WP[0], DOOR_INSIDE_WP[1], 0.0))
            waypoints.append((DOOR_OUTSIDE_WP[0], DOOR_OUTSIDE_WP[1], 0.0))
        elif x > WALL_X + 0.15 and gx < WALL_X - 0.15:
            # Возврат снаружи в комнату
            waypoints.append((DOOR_OUTSIDE_WP[0], DOOR_OUTSIDE_WP[1], math.pi))
            waypoints.append((DOOR_INSIDE_WP[0], DOOR_INSIDE_WP[1], math.pi))

        waypoints.append((gx, gy, gyaw))
        return waypoints

    def check_front_obstacle(self):
        """Анализирует скан лидара в переднем секторе [-35°, +35°].

        Возвращает:
          (is_blocked: bool, min_dist: float,detour_side: int)
          где detour_side = +1 (объезд слева) или -1 (объезд справа).
        """
        ranges = self.lidar.getRangeImage()
        if not ranges:
            return False, float('inf'), 1

        n = len(ranges)
        center = n // 2
        half_cone = max(1, int(n * (35.0 / 360.0)))
        front_sector = [
            r for r in ranges[center - half_cone:center + half_cone + 1]
            if not math.isinf(r) and not math.isnan(r) and r > 0.08
        ]
        min_front = min(front_sector) if front_sector else float('inf')

        # Сравниваем свободное пространство слева и справа (секторы 35°..95°)
        side_span = max(1, int(n * (60.0 / 360.0)))
        left_sector = [
            r for r in ranges[center - half_cone - side_span:center - half_cone]
            if not math.isinf(r) and not math.isnan(r)
        ]
        right_sector = [
            r for r in ranges[center + half_cone:center + half_cone + side_span]
            if not math.isinf(r) and not math.isnan(r)
        ]
        avg_left = sum(left_sector) / len(left_sector) if left_sector else 4.0
        avg_right = sum(right_sector) / len(right_sector) if right_sector else 4.0
        detour_side = 1 if avg_left >= avg_right else -1

        return (min_front < D_BLOCK), min_front, detour_side

    def compute_detour_waypoints(self, current_goal, detour_side):
        """Строит точку бокового обхода препятствия в мировой системе координат."""
        x, y, yaw = self.get_pose()
        gx, gy, gyaw = current_goal
        heading = math.atan2(gy - y, gx - x)
        # Смещаемся на 0.65 м перпендикулярно линии движения и на 0.75 м вперёд
        lat_angle = heading + detour_side * (math.pi / 2.0)
        wp1 = (
            x + 0.65 * math.cos(lat_angle) + 0.25 * math.cos(heading),
            y + 0.65 * math.sin(lat_angle) + 0.25 * math.sin(heading),
            gyaw
        )
        wp2 = (
            wp1[0] + 0.75 * math.cos(heading),
            wp1[1] + 0.75 * math.sin(heading),
            gyaw
        )
        return [wp1, wp2]