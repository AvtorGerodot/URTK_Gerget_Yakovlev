# -*- coding: utf-8 -*-
"""Главный контроллер миссии KUKA youBot: доставка 3 коробок по QR-кодам через препятствия."""
import csv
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
from navigation_lidar import YoubotNavigator, wrap_angle  # noqa: E402
from qr_perception import read_box_target  # noqa: E402

LOGDIR = os.path.join(os.path.dirname( os.path.dirname(HERE)), 'logs')
os.makedirs(LOGDIR, exist_ok=True)

# Ключевые координаты мира (соответствуют вашему файлу world.wbt)
HOME_POSE = (-4.0, 0.0, 0.0)
BOX_DEFS = ['BOX_QR_1', 'BOX_QR_2', 'BOX_QR_3']
PICKUP_APPROACH_DIST = 0.52
TABLE_CLEARANCE = 0.42  # от края столешницы до центра базы, м
DELIVERY_TABLE_HALF_WIDTH = 0.30
ARRIVAL_POSITION_TOL = 0.065
ARRIVAL_YAW_TOL = 0.08
ARM_TOL = 0.04

ARM_POSES = {
    'stow_empty': (0.0, 1.57, -2.635, 1.78, 0.0),
    'stow_held': (0.0, 0.678, 0.682, 1.74, 0.0),
    'table': (0.0, 0.0, -0.77, -1.21, 0.0),
}

R = Supervisor()
DT = int(R.getBasicTimeStep())

if TEST_WHEELS:
    nav = YoubotNavigator(R, DT)
else:
    from navigation_nav2 import Nav2Navigator

    nav = Nav2Navigator(R, DT)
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
        nav.step()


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
    """Передаёт позу назначения Nav2 после разрешения супервизора."""
    nav.wait_until_ready(step_sim)
    if not command(go_event, lambda: None, f'goal=({goal_pose[0]:.2f}, {goal_pose[1]:.2f})'):
        raise RuntimeError(f'Супервизор запретил команду движения {go_event}')

    def step_with_cargo():
        if carrying_box is not None:
            x, y, _ = nav.get_pose()
            carrying_box.getField('translation').setSFVec3f([x, y, 0.24])
            carrying_box.resetPhysics()
        step_sim()

    if not nav.navigate(goal_pose, step_with_cargo):
        event('b_block', 'Nav2 прервал планирование или движение')
        if not command('b_replan', lambda: None, 'Повторная цель Nav2'):
            raise RuntimeError('Супервизор запретил перепланирование')
        if not nav.navigate(goal_pose, step_with_cargo):
            event('b_block', 'Повторная попытка Nav2 завершилась отказом')
            raise RuntimeError(f'Nav2 не достиг цели {goal_pose}')

    for _ in range(10):
        step_with_cargo()
    x, y, yaw = nav.get_pose()
    gx, gy, gyaw = goal_pose
    position_error = math.hypot(x - gx, y - gy)
    yaw_error = abs(wrap_angle(yaw - gyaw))
    if position_error > ARRIVAL_POSITION_TOL or yaw_error > ARRIVAL_YAW_TOL:
        raise RuntimeError(f'Поза после остановки {(x, y, yaw)} вне допуска цели {goal_pose}')
    event('b_arrive', f'at ({x:.2f}, {y:.2f})')


def run_mission():
    set_arm('stow_empty')
    set_gripper(True)
    while not arm_settled('stow_empty'):
        step_sim()

    pickup_table = R.getFromDef('PICKUP_TABLE')
    _, table_length, _ = pickup_table.getField('size').getSFVec3f()
    table_edge_y = pickup_table.getPosition()[1] - table_length / 2

    for idx, box_def in enumerate(BOX_DEFS, start=1):
        print(f'\n--- ЦИКЛ ДОСТАВКИ КОРОБКИ #{idx} ({box_def}) ---')
        box_node = R.getFromDef(box_def)
        if box_node is None:
            raise RuntimeError(f'Узел {box_def} не найден в мире Webots!')

        box_pos = box_node.getPosition()
        # Все парковки вдоль передней кромки стола, с учётом габарита базы.
        pickup_y = min(box_pos[1] - PICKUP_APPROACH_DIST, table_edge_y - TABLE_CLEARANCE)
        pickup_pose = (box_pos[0], pickup_y, math.pi / 2.0)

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
        delivery_pose = nav.delivery_pose(tx - DELIVERY_TABLE_HALF_WIDTH - TABLE_CLEARANCE, ty)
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
    print('\nВсе 3 коробки успешно доставлены! Лог сохранён в logs/mission_qr_log.csv')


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
        R.step(0)
        if not TEST_WHEELS:
            nav.close()
