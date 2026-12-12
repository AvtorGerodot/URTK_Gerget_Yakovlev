# -*- coding: utf-8 -*-
"""Главный контроллер миссии KUKA youBot: доставка 3 коробок по QR-кодам через препятствия."""
import csv
import math
import os
import sys

import numpy as np

from controller import Supervisor


from wheel_test import run_wheel_test
TEST_WHEELS = False    # True - только тест базы, False - обычная миссия



HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from supervisor_runtime import Supervisor as DesSupervisor  # noqa: E402
from navigation_lidar import YoubotNavigator, wrap_angle  # noqa: E402
from manipulation import BoxHandler, GripLoss, ManipulationError, TRAY_CENTER, Unreachable  # noqa: E402
from qr_perception import decode_qr_from_camera  # noqa: E402

LOGDIR = os.path.join(os.path.dirname( os.path.dirname(HERE)), 'logs')
os.makedirs(LOGDIR, exist_ok=True)

# Позы, заданные миссией в координатах GPS.
HOME_POSE = (-4.0, 0.0, 0.0)
PICKUP_X = -3.16
BOXES = [('BOX_QR_1', 1.30), ('BOX_QR_2', 1.50), ('BOX_QR_3', 1.70)]
DELIVERY_APPROACH = 0.54
ARRIVAL_POSITION_TOL = 0.065
ARRIVAL_YAW_TOL = 0.08


R = Supervisor()
DT = int(R.getBasicTimeStep())

if TEST_WHEELS:
    nav = YoubotNavigator(R, DT)
else:
    from navigation_nav2 import Nav2Navigator

    nav = Nav2Navigator(R, DT)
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


def skill(start, done, action, info='', confirmation=None):
    if not command(start, lambda: None, info):
        raise RuntimeError(f'Супервизор запретил команду {start}')
    result = action()
    event(done, confirmation(result) if confirmation else info)
    return result


def read_qr(handler, camera):
    camera.enable(DT * 2)
    try:
        deadline = R.getTime() + 4.0
        while R.getTime() < deadline:
            handler.pause(0.13)
            _, target = decode_qr_from_camera(camera)
            if target is not None:
                return target
    finally:
        camera.disable()
    return None


def navigate_supervised(goal_pose, go_event, check_cargo=None):
    """Передаёт позу назначения Nav2 после разрешения супервизора."""
    nav.wait_until_ready(step_sim)

    def parking_pose():
        if go_event == 'b_go_deliver':
            return nav.delivery_pose(*goal_pose[:2])
        return goal_pose

    approach = parking_pose()
    if not command(go_event, lambda: None, f'goal=({approach[0]:.2f}, {approach[1]:.2f})'):
        raise RuntimeError(f'Супервизор запретил команду движения {go_event}')

    def step_with_cargo():
        step_sim()
        if check_cargo is not None:
            check_cargo()

    if not nav.navigate(approach, step_with_cargo):
        event('b_block', 'Nav2 прервал планирование или движение')
        # После остановки карта стоимости успевает принять свежие сканы.
        retry_at = R.getTime() + 1.0
        while R.getTime() < retry_at:
            step_with_cargo()
        approach = parking_pose()
        if not command('b_replan', lambda: None, f'goal=({approach[0]:.2f}, {approach[1]:.2f})'):
            raise RuntimeError('Супервизор запретил перепланирование')
        if not nav.navigate(approach, step_with_cargo):
            event('b_block', 'Повторная попытка Nav2 завершилась отказом')
            if go_event == 'b_go_table':
                return False
            raise RuntimeError(f'Nav2 не достиг цели {approach}')

    for _ in range(10):
        step_with_cargo()
    x, y, yaw = nav.get_pose()
    gx, gy, gyaw = approach
    position_error = math.hypot(x - gx, y - gy)
    yaw_error = abs(wrap_angle(yaw - gyaw))
    if position_error > ARRIVAL_POSITION_TOL or yaw_error > ARRIVAL_YAW_TOL:
        raise RuntimeError(f'Поза после остановки {(x, y, yaw)} вне допуска цели {approach}')
    event('b_arrive', f'at ({x:.2f}, {y:.2f})')
    return True


def check_pickup_support(box):
    """Куб должен устойчиво стоять на исходном столе всей нижней гранью."""
    table = R.getFromDef('PICKUP_TABLE')
    center = np.array(table.getPosition())
    size = np.array(table.getField('size').getSFVec3f())
    position = np.array(box.getPosition())
    rotation = np.array(box.getOrientation()).reshape(3, 3)
    extent = 0.03 * np.abs(rotation).sum(axis=1)
    on_table = (
        np.all(np.abs(position[:2] - center[:2]) + extent[:2] <= size[:2] / 2)
        and abs(position[2] - extent[2] - center[2] - size[2]) < 0.004
        and rotation[2, 2] > 0.99
        and np.linalg.norm(box.getVelocity()[:3]) < 0.02
    )
    if not on_table:
        raise ManipulationError(f'Нет устойчивой опоры на столе загрузки: {position.round(3)}')


def pickup(handler, box, box_def, camera):
    check_pickup_support(box)
    original = box.getPosition()
    try:
        skill('a_reach', 'a_reached', lambda: handler.reach(box), box_def)
    except Unreachable as exc:
        check_pickup_support(box)
        event('a_unreachable', str(exc))
        skill('a_clear', 'a_cleared', handler.clear_pickup)
        return None
    try:
        skill('g_close', 'g_ok', lambda: handler.grasp(box), box_def,
              lambda height: f'{box_def}, подъём {height:.3f} м')
    except GripLoss as exc:
        check_pickup_support(box)
        event('g_miss', str(exc))
        skill('a_clear', 'a_cleared', handler.clear_pickup)
        return None

    skill('a_present', 'a_presented', handler.present, 'коробка перед камерой')
    destination = read_qr(handler, camera)
    if destination is not None:
        event('v_qr_ok', f'target={destination}')
        return destination

    event('v_unread', 'QR не прочитан за 4 с')
    for other_def, _ in BOXES:
        if other_def == box_def:
            continue
        other = R.getFromDef(other_def)
        if other is not None and math.dist(original, other.getPosition()) < 0.10:
            raise ManipulationError('Исходное место занято')
    target = handler.local(original)
    above = skill('a_return', 'a_returned', lambda: handler.prepare_place(target))
    skill('g_return', 'g_returned', lambda: handler.place(target, above), box_def)
    check_pickup_support(box)
    skill('a_stow', 'a_stowed', handler.stow)
    return None


def run_mission(handler):
    camera = R.getDevice('qr_camera')
    handler.open()
    handler.stow()
    nav.scan_enabled = True

    skipped = []
    for index, (box_def, slot_y) in enumerate(BOXES):
        if index:
            sup.reset_cycle()
        print(f'\n--- ЦИКЛ ДОСТАВКИ КОРОБКИ #{index + 1} ({box_def}) ---')
        box = R.getFromDef(box_def)
        if box is None:
            raise ManipulationError(f'Коробка {box_def} отсутствует в сцене')

        arrived = navigate_supervised((PICKUP_X, slot_y, 0.0), 'b_go_table')
        destination = None
        if arrived:
            nav.scan_enabled = False
            destination = pickup(handler, box, box_def, camera)
        if destination is None:
            check_pickup_support(box)
            nav.scan_enabled = True
            navigate_supervised(HOME_POSE, 'b_skip', lambda: check_pickup_support(box))
            skipped.append(box_def)
            print(f'Пропуск {box_def}: робот вернулся без груза')
            continue

        above = skill('a_to_tray', 'a_on_tray', lambda: handler.prepare_place(TRAY_CENTER))
        skill('g_release_tray', 'g_on_tray', lambda: handler.place(TRAY_CENTER, above),
              'открыть схват над лотком', lambda _: 'коробка лежит на лотке')
        skill('a_stow', 'a_stowed', handler.stow)
        nav.scan_enabled = True

        tx, ty, _ = destination
        navigate_supervised(
            (tx - DELIVERY_APPROACH, ty, 0.0), 'b_go_deliver',
            check_cargo=lambda: handler.check_supported(box, TRAY_CENTER),
        )
        nav.scan_enabled = False

        skill('a_from_tray', 'a_at_tray', lambda: handler.reach(box), box_def)
        skill('g_reload', 'g_loaded', lambda: handler.grasp(box), box_def,
              lambda height: f'{box_def}, подъём с лотка {height:.3f} м')
        target = handler.local(destination)
        above = skill('a_to_target', 'a_at_target', lambda: handler.prepare_place(target))
        skill('g_put', 'g_placed', lambda: handler.place(target, above),
              f'цель {destination}', lambda _: f'измерено {tuple(round(p, 3) for p in box.getPosition())}')
        skill('a_stow', 'a_stowed', handler.stow)
        nav.scan_enabled = True
        navigate_supervised(HOME_POSE, 'b_go_home')

    print(f'Доставлено {len(BOXES) - len(skipped)} из {len(BOXES)}. '
          f'Пропущено: {", ".join(skipped) or "нет"}. Журнал: logs/mission_qr_log.csv')


def save_log():
    with open(os.path.join(LOGDIR, 'mission_qr_log.csv'), 'w', newline='', encoding='utf-8') as fh:
        writer = csv.writer(fh)
        writer.writerow(['t', 'kind', 'name', 'model_state', 'info'])
        writer.writerows(log_rows)


if __name__ == '__main__':
    handler = None
    try:
        if TEST_WHEELS:
            run_wheel_test(R, nav, DT, LOGDIR)
        else:
            handler = BoxHandler(R, DT, step_sim)
            run_mission(handler)
    except (RuntimeError, TimeoutError, ValueError) as error:
        if handler is not None:
            handler.hold()
        event('mission_failed', str(error))
        raise
    finally:
        nav.stop()
        if not TEST_WHEELS:
            save_log()
            nav.close()
        R.step(0)
