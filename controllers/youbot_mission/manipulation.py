"""Контактный захват и перекладка коробки манипулятором youBot."""

import math

import numpy as np


ARM_ORIGIN = 0.156
SHOULDER_OFFSET = 0.033
SHOULDER_HEIGHT = 0.147
LINKS = (0.155, 0.135, 0.202)
TOOL_PITCH = -1.975
STOWED = (0.0, 0.1, -0.75, 0.65, 0.0)
TRAY_CENTER = np.array([-0.14, 0.12, 0.0985])
TRANSFER_HEIGHT = 0.30
TRANSFER_RADIUS = 0.34
CONTACT_HEIGHT = 0.027
LIFT_CLEARANCE = 0.055
GRIP_POSITION = 0.017


class ManipulationError(RuntimeError):
    pass


class Unreachable(ManipulationError):
    """Кинематическое ограничение при подходе."""


class GripLoss(ManipulationError):
    """Не подтверждён контакт с грузом или его подъём."""


def tool_position(joints):
    yaw, shoulder, elbow, wrist, _ = joints
    pitch = np.cumsum([shoulder, elbow, wrist])
    radial = SHOULDER_OFFSET - np.dot(LINKS, np.sin(pitch))
    return np.array([
        ARM_ORIGIN + radial * math.cos(yaw),
        radial * math.sin(yaw),
        SHOULDER_HEIGHT + np.dot(LINKS, np.cos(pitch)),
    ])


def inverse_kinematics(point):
    x, y, z = point
    yaw = math.atan2(y, x - ARM_ORIGIN)
    l1, l2, tool = LINKS
    radial = math.hypot(x - ARM_ORIGIN, y) - SHOULDER_OFFSET + tool * math.sin(TOOL_PITCH)
    vertical = z - SHOULDER_HEIGHT - tool * math.cos(TOOL_PITCH)
    cosine = (radial ** 2 + vertical ** 2 - l1 ** 2 - l2 ** 2) / (2 * l1 * l2)
    if not -1 <= cosine <= 1:
        raise Unreachable(f'Точка вне рабочей зоны руки {point.round(3)}')
    elbow = -math.acos(cosine)
    shoulder = math.atan2(-radial, vertical) - math.atan2(l2 * math.sin(elbow), l1 + l2 * cosine)
    return np.array([yaw, shoulder, elbow, TOOL_PITCH - shoulder - elbow, 0.0])


class BoxHandler:
    def __init__(self, robot, dt, step):
        self.robot = robot
        self.base = robot.getSelf()
        self.dt = dt / 1000
        self.step = step
        self.arm = [robot.getDevice(f'arm{i}') for i in range(1, 6)]
        self.fingers = [robot.getDevice(f'finger::{side}') for side in ('left', 'right')]
        self.arm_sensors = [motor.getPositionSensor() for motor in self.arm]
        self.finger_sensors = [motor.getPositionSensor() for motor in self.fingers]
        self.lower = np.array([motor.getMinPosition() for motor in self.arm])
        self.upper = np.array([motor.getMaxPosition() for motor in self.arm])
        self.held = None
        self.tool_offset = None

        for sensor in self.arm_sensors + self.finger_sensors:
            sensor.enable(dt)
        for motor in self.arm:
            motor.setVelocity(0.65)
        for motor in self.fingers:
            motor.setVelocity(0.022)
            motor.setAvailableForce(18.0)

    def joints(self):
        return np.array([sensor.getValue() for sensor in self.arm_sensors])

    def set_arm(self, target):
        if np.any(target < self.lower) or np.any(target > self.upper):
            raise Unreachable(f'Поза превышает пределы суставов {np.round(target, 3)}')
        for motor, value in zip(self.arm, target):
            motor.setPosition(float(value))

    def pause(self, duration):
        for _ in range(math.ceil(duration / self.dt)):
            self.step()
            self.check_grasp()

    def settle(self, target):
        started = self.robot.getTime()
        while np.max(np.abs(self.joints() - target)) > 0.012:
            if self.robot.getTime() - started > 14.0:
                raise ManipulationError(
                    f'Рука не достигла позы {np.round(target, 3)}, измерено {self.joints().round(3)}'
                )
            self.step()
            self.check_grasp()
        self.pause(0.12)

    def move_joints(self, target):
        self.set_arm(target)
        self.settle(target)

    def hold(self):
        angles = self.joints()
        if np.all(np.isfinite(angles)):
            self.set_arm(np.clip(angles, self.lower, self.upper))

    def local(self, point):
        rotation = np.asarray(self.base.getOrientation()).reshape((3, 3))
        return rotation.T @ (np.asarray(point) - self.base.getPosition())

    def box_position(self, box):
        return self.local(box.getPosition())

    def line(self, target, speed=0.065):
        start = tool_position(self.joints())
        count = max(1, math.ceil(np.linalg.norm(target - start) / (speed * self.dt)))
        for fraction in np.linspace(0.0, 1.0, count + 1)[1:]:
            joints = inverse_kinematics(start + fraction * (target - start))
            self.set_arm(joints)
            self.step()
            self.check_grasp()
        self.settle(joints)

    def polar(self, yaw, radius=TRANSFER_RADIUS, height=TRANSFER_HEIGHT):
        return np.array([ARM_ORIGIN + radius * math.cos(yaw), radius * math.sin(yaw), height])

    def azimuth(self, point):
        return math.atan2(point[1], point[0] - ARM_ORIGIN)

    def turn_above_base(self, yaw):
        initial = self.joints()[0]
        self.line(self.polar(initial))
        # Поворот в горизонтальной плоскости с постоянной высотой и вылетом.
        self.arm[0].setVelocity(0.34)
        try:
            self.move_joints(inverse_kinematics(self.polar(yaw)))
        finally:
            self.arm[0].setVelocity(0.65)

    def open(self):
        for motor in self.fingers:
            motor.setPosition(0.025)
        self.pause(1.25)

    def stow(self):
        if self.held is not None:
            raise ManipulationError('Для движения коробка должна лежать в лотке')
        self.move_joints(STOWED)

    def reach(self, box):
        contact = self.box_position(box) + [0, 0, CONTACT_HEIGHT]
        above = contact + [0, 0, LIFT_CLEARANCE]
        # Недостижимую коробку обнаруживаем до движения к краю стола.
        for point in (above, contact):
            angles = inverse_kinematics(point)
            if np.any(angles < self.lower) or np.any(angles > self.upper):
                raise Unreachable(f'Поза захвата вне пределов суставов: {angles.round(3)}')
        self.move_joints(inverse_kinematics(self.polar(self.azimuth(contact))))
        self.line(above)
        self.line(contact, speed=0.032)

    def clear_pickup(self):
        # Вызывается только после проверки опоры на столе загрузки.
        self.held = None
        self.tool_offset = None
        self.open()
        if not all(sensor.getValue() >= 0.024 for sensor in self.finger_sensors):
            raise ManipulationError('Схват не раскрылся после промаха')
        tool = tool_position(self.joints())
        if tool[2] < TRANSFER_HEIGHT:
            self.line(tool + [0, 0, LIFT_CLEARANCE])
        self.stow()

    def check_grasp(self):
        if self.held is None:
            return
        fingers = [sensor.getValue() for sensor in self.finger_sensors]
        separation = self.box_position(self.held) - tool_position(self.joints())
        if sum(fingers) < 2 * GRIP_POSITION - 0.002 or np.linalg.norm(separation) > 0.060:
            raise GripLoss(
                f'Схват потерял коробку: пальцы {np.round(fingers, 3)}, '
                f'смещение {separation.round(3)}, суставы {self.joints().round(3)}'
            )

    def grasp(self, box):
        before = self.box_position(box)
        for motor in self.fingers:
            motor.setPosition(GRIP_POSITION)
        self.pause(1.25)
        self.held = box
        self.check_grasp()
        tool = tool_position(self.joints())
        self.line(tool + [0, 0, LIFT_CLEARANCE])
        after = self.box_position(box)
        if after[2] - before[2] < LIFT_CLEARANCE - 0.015:
            raise GripLoss('Коробка не поднялась вместе со схватом')
        self.tool_offset = tool_position(self.joints())[2] - after[2]
        return after[2] - before[2]

    def present(self):
        # Камера движется вместе со схватом. Поднимаем коробку,
        # чтобы считать верхнюю грань вдали от соседних коробок.
        self.turn_above_base(0.0)

    def prepare_place(self, target):
        contact = target + [0, 0, self.tool_offset + 0.003]
        above = self.placement_hover(contact)
        self.turn_above_base(self.azimuth(target))
        self.line(above)
        self.line(contact, speed=0.030)
        return above

    def placement_hover(self, contact):
        # Смещённая парковка увеличивает вылет. Запас по высоте выбирается
        # из достижимых поз, чтобы подвести груз сверху даже у края зоны.
        for clearance in (LIFT_CLEARANCE, 0.045, 0.035, 0.025):
            candidate = contact + [0, 0, clearance]
            try:
                joints = inverse_kinematics(candidate)
            except ManipulationError:
                continue
            if np.all((self.lower <= joints) & (joints <= self.upper)):
                return candidate
        raise ManipulationError(f'Нет достижимого подхода сверху к точке {contact.round(3)}')

    def place(self, target, above):
        box, self.held = self.held, None
        self.open()
        self.line(above, speed=0.038)
        self.pause(0.20)
        self.check_supported(box, target)

    def check_supported(self, box, target):
        position = self.box_position(box)
        if np.linalg.norm(position[:2] - target[:2]) > 0.032 or abs(position[2] - target[2]) > 0.016:
            raise ManipulationError(f'Коробка вне опоры: {position.round(3)}, цель {target.round(3)}')
