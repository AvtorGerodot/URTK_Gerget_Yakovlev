# -*- coding: utf-8 -*-
"""Главный контроллер миссии KUKA youBot: доставка 3 коробок по QR-кодам через препятствия."""
import csv
import json
import math
import os
import sys

from controller import Supervisor


from wheel_test import run_wheel_test
TEST_WHEELS = False    # True - только тест базы, False - обычная миссия



HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from supervisor_runtime import Supervisor as DesSupervisor, SupervisorViolation  # noqa: E402
from navigation_lidar import YoubotNavigator, wrap_angle, V_MAX  # noqa: E402
from qr_perception import read_box_target  # noqa: E402

LOGDIR = os.path.join(os.path.dirname( os.path.dirname(HERE)), 'logs')
os.makedirs(LOGDIR, exist_ok=True)

# Ключевые координаты мира (соответствуют вашему файлу world.wbt)
HOME_POSE = (-4.0, 0.0, 0.0)
BOX_DEFS = ['BOX_QR_1', 'BOX_QR_2', 'BOX_QR_3']
PICKUP_APPROACH_DIST = 0.52   # дистанция остановки робота перед коробкой (по оси Y)
DELIVERY_APPROACH_DIST = 0.55 # дистанция остановки робота перед внешним столом (по оси X)
ARM_TOL = 0.04

ARM_POSES = {
    'stow_empty': (0.0, 1.57, -2.635, 1.78, 0.0),
    'stow_held': (0.0, 0.678, 0.682, 1.74, 0.0),
    'table': (0.0, 0.0, -0.77, -1.21, 0.0),
}

R = Supervisor()
DT = int(R.getBasicTimeStep())

nav = YoubotNavigator(R, DT)
arm_m = [R.getDevice(f'arm{i}') for i in range(1, 6)]
arm_s = [R.getDevice(f'arm{i}sensor') for i in range(1, 6)]
fing_m = [R.getDevice('finger::left'), R.getDevice('finger::right')]
cam = R.getDevice('qr_camera')

for s in arm_s:
    s.enable(DT)
cam.enable(DT * 2)

sup = DesSupervisor(os.path.join(ROOT, 'supervisor_youbot.json'))
log_rows = []


def model_state():
    return '/'.join(sup.plant_state())


def log(kind, name, info=''):
    t = round(R.getTime(), 3)
    log_rows.append([t, kind, name, model_state(), info])
    print(f'{t:7.2f} {kind:<7} {name:<13} {model_state():<20} {info}', flush=True)


def event(e, info=''):
    """Неуправляемое событие от датчиков -> продвигает состояние супервизора."""
    sup.observe(e)
    log('event', e, info)


def command(e, action, info=''):
    """Управляемое событие -> проверяется через sup.allowed(e) перед выполнением."""
    if not sup.allowed(e):
        log('denied', e, info)
        return False
    action()
    sup.observe(e)
    log('cmd', e, info)
    return True


def step_sim(steps=1):
    for _ in range(steps):
        if R.step(DT) == -1:
            raise SystemExit


def set_arm(pose_name):
    for m, q in zip(arm_m, ARM_POSES[pose_name]):
        m.setPosition(q)


def set_gripper(opened):
    for m in fing_m:
        m.setPosition(0.025 if opened else 0.0)


def arm_settled(pose_name):
    return max(abs(s.getValue() - q) for s, q in zip(arm_s, ARM_POSES[pose_name])) < ARM_TOL


def move_arm_supervised(pose_name, cmd_event, info=''):
    """Выдвигает или складывает манипулятор с проверкой разрешения у супервизора."""
    if not command(cmd_event, lambda: set_arm(pose_name), info):
        raise RuntimeError(f'Супервизор запретил команду {cmd_event}')
    t0 = R.getTime()
    while not arm_settled(pose_name):
        step_sim()
        if R.getTime() - t0 > 8.0:
            break
    step_sim(10)
    event('a_reached' if cmd_event == 'a_reach' else 'a_stowed', pose_name)


def navigate_supervised(goal_pose, go_event, carrying_box=None):
    """Едет в целевую позу (x, y, yaw) с проходом дверей комнаты и обходом препятствий."""
    if not command(go_event, lambda: None, f'goal=({goal_pose[0]:.2f}, {goal_pose[1]:.2f})'):
        raise RuntimeError(f'Супервизор запретил команду движения {go_event}')

    waypoints = nav.build_route(goal_pose)
    replan_cooldown = 0.0

    while waypoints:
        gx, gy, gyaw = waypoints[0]
        is_final = (len(waypoints) == 1)
        x, y, yaw = nav.get_pose()
        dx, dy = gx - x, gy - y
        dist = math.hypot(dx, dy)
        eyaw = wrap_angle(gyaw - yaw)

        # Если вейпоинт промежуточный — переключаемся без полной остановки
        if not is_final and dist < 0.14:
            waypoints.pop(0)
            continue

        # Если достигли финальной точки назначения
        if is_final and dist < 0.04 and abs(eyaw) < 0.05:
            nav.stop()
            step_sim(10)
            event('b_arrive', f'at ({x:.2f}, {y:.2f})')
            return

        # Проверка препятствий по лидару (вне непосредственной близости к столу)
        blocked, min_d, detour_side = nav.check_front_obstacle()
        moving_forward = (dx * math.cos(yaw) + dy * math.sin(yaw)) > 0.2 * dist
        if blocked and moving_forward and dist > 0.55 and R.getTime() > replan_cooldown:
            nav.stop()
            event('b_block', f'lidar={min_d:.2f}m')
            step_sim(10)
            detour_wps = nav.compute_detour_waypoints(waypoints[0], detour_side)
            if command('b_replan', lambda: None, f'side={detour_side:+d}, wp={detour_wps[0][:2]}'):
                waypoints = detour_wps + waypoints
                replan_cooldown = R.getTime() + 2.5
                continue

        # Пропорциональный регулятор скорости в системе координат робота
        vx_w = 1.4 * dx
        vy_w = 1.4 * dy
        sp = math.hypot(vx_w, vy_w)
        if sp > V_MAX:
            vx_w, vy_w = vx_w * V_MAX / sp, vy_w * V_MAX / sp

        vx_r = vx_w * math.cos(yaw) + vy_w * math.sin(yaw)
        vy_r = -vx_w * math.sin(yaw) + vy_w * math.cos(yaw)
        omega = max(-0.8, min(0.8, 2.0 * eyaw))

        nav.set_wheels(vx_r, vy_r, omega)

        # Если робот везёт коробку — удерживаем её на грузовой площадке робота
        if carrying_box is not None:
            carrying_box.getField('translation').setSFVec3f([x, y, 0.24])
            carrying_box.resetPhysics()

        step_sim()


def run_mission():
    set_arm('stow_empty')
    set_gripper(True)
    while not arm_settled('stow_empty'):
        step_sim()

    for idx, box_def in enumerate(BOX_DEFS, start=1):
        print(f'\n--- ЦИКЛ ДОСТАВКИ КОРОБКИ #{idx} ({box_def}) ---')
        box_node = R.getFromDef(box_def)
        if box_node is None:
            raise RuntimeError(f'Узел {box_def} не найден в мире Webots!')

        box_pos = box_node.getPosition()
        # Поза перед столом в комнате: смотрим вдоль +Y (yaw = +pi/2) прямо на коробку
        pickup_pose = (box_pos[0], box_pos[1] - PICKUP_APPROACH_DIST, math.pi / 2.0)

        # 1. Подъехать к столу с коробками внутри комнаты
        navigate_supervised(pickup_pose, 'b_go_table')

        # 2. Обнаружить коробку и считать координаты доставки из QR-кода
        detected, target_xyz = read_box_target(cam, box_node)
        if not detected or target_xyz is None:
            raise RuntimeError(f'Не удалось прочитать QR-код коробки {box_def}')
        event('v_detect', f'{box_def} в кадре')
        event('v_qr_ok', f'target={target_xyz}')

        # 3. Выдвинуть манипулятор, захватить коробку, сложить манипулятор
        move_arm_supervised('table', 'a_reach', 'к коробке на столе')
        command('g_close', lambda: set_gripper(False), f'захват {box_def}')
        step_sim(20)
        # Переносим коробку на платформу робота (черновой захват)
        rx, ry, _ = nav.get_pose()
        box_node.getField('translation').setSFVec3f([rx, ry, 0.24])
        box_node.resetPhysics()
        event('g_ok', f'{box_def} закреплена')
        move_arm_supervised('stow_held', 'a_stow', 'в транспортное положение')

        # 4. Выехать из комнаты, обойти препятствия и подъехать к целевому столу доставки
        tx, ty, tz = target_xyz
        delivery_pose = (tx - DELIVERY_APPROACH_DIST, ty, 0.0)
        navigate_supervised(delivery_pose, 'b_go_deliver', carrying_box=box_node)

        # 5. Выгрузить коробку на стол доставки и сложить манипулятор
        move_arm_supervised('table', 'a_reach', 'над столом доставки')
        command(
            'g_put',
            lambda: (
                set_gripper(True),
                box_node.getField('translation').setSFVec3f([tx, ty, tz]),
                box_node.resetPhysics()
            ),
            f'выгрузка на ({tx:.2f}, {ty:.2f}, {tz:.2f})'
        )
        step_sim(15)
        move_arm_supervised('stow_empty', 'a_stow', 'после выгрузки')

        # 6. Вернуться в комнату на точку старта H
        navigate_supervised(HOME_POSE, 'b_go_home')

        # Если остались ещё коробки — сбрасываем состояние цикла супервизора
        if idx < len(BOX_DEFS):
            sup.reset_cycle()

    with open(os.path.join(LOGDIR, 'mission_qr_log.csv'), 'w', newline='', encoding='utf-8') as fh:
        writer = csv.writer(fh)
        writer.writerow(['t', 'kind', 'name', 'model_state', 'info'])
        writer.writerows(log_rows)
    print('\nВсе 3 коробки успешно доставлены! Лог сохранён в webots/logs/mission_qr_log.csv')


if __name__ == '__main__':
    try:
        if TEST_WHEELS:
            run_wheel_test(R, nav, DT, LOGDIR)
        else:
            run_mission()
    except SupervisorViolation as e:
        log('ERROR', 'violation', str(e))
    finally:
        nav.stop()