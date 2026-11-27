# -*- coding: utf-8 -*-
"""Поза, датчики и привод меканум-колёс KUKA youBot."""
import math

V_MAX = 0.35          # м/с, максимальная линейная скорость
W_MAX = 0.8           # рад/с, максимальная угловая скорость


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

    def step(self):
        if self.robot.step(self.dt) == -1:
            raise SystemExit

    def get_pose(self):
        """Возвращает (x, y, yaw) робота в мировой системе координат ENU."""
        pos = self.gps.getValues()
        c = self.compass.getValues()
        # В Webots ENU компас возвращает вектор севера; курс yaw вокруг оси Z:
        yaw = math.atan2(c[0], c[1])
        return pos[0], pos[1], yaw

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
