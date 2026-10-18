# -*- coding: utf-8 -*-
"""Диагностика базы youBot: четыре команды по 2 с, замер смещения и поворота."""
import csv
import math
import os

PHASES = [
    # имя, (vx, vy, omega), ожидаемое тело-смещение (dx, dy), ожидаемый dyaw
    ('forward', (0.15, 0.0, 0.0), (0.30, 0.0), 0.0),
    ('left',    (0.0, 0.15, 0.0), (0.0, 0.30), 0.0),
    ('rotate',  (0.0, 0.0, 0.3),  (0.0, 0.0),  0.6),
    ('stop',    (0.0, 0.0, 0.0),  (0.0, 0.0),  0.0),
]
T_PHASE = 2.0
T_PAUSE = 1.0
TOL_POS = 0.08     # м, допуск по смещению
TOL_YAW = 0.15     # рад, допуск по повороту


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def run_wheel_test(robot, nav, dt, logdir):
    imu = robot.getDevice('inertial unit')
    imu.enable(dt)
    sensors = [robot.getDevice(f'wheel{i}sensor') for i in range(1, 5)]
    sensors = [s for s in sensors if s is not None]
    for s in sensors:
        s.enable(dt)

    def step(n=1):
        for _ in range(n):
            if robot.step(dt) == -1:
                raise SystemExit

    def pose():
        p = nav.gps.getValues()
        return p[0], p[1], imu.getRollPitchYaw()[2]

    step(10)  # первые значения датчиков
    rows = []
    print('\n=== ТЕСТ БАЗЫ ===')

    for name, (vx, vy, w), (ex_dx, ex_dy), ex_dyaw in PHASES:
        nav.stop()
        t_end = robot.getTime() + T_PAUSE
        while robot.getTime() < t_end:
            step()

        x0, y0, yaw0 = pose()
        s0 = [s.getValue() for s in sensors]
        t0 = robot.getTime()
        while robot.getTime() - t0 < T_PHASE:
            nav.set_wheels(vx, vy, w)
            step()
        x1, y1, yaw1 = pose()
        s1 = [s.getValue() for s in sensors]
        nav.stop()

        dx, dy = x1 - x0, y1 - y0
        dxb = dx * math.cos(yaw0) + dy * math.sin(yaw0)    # в системе робота
        dyb = -dx * math.sin(yaw0) + dy * math.cos(yaw0)
        dyaw = _wrap(yaw1 - yaw0)
        dq = [round(b - a, 2) for a, b in zip(s0, s1)]

        ok = (abs(dxb - ex_dx) < TOL_POS + 0.3 * abs(ex_dx)
              and abs(dyb - ex_dy) < TOL_POS + 0.3 * abs(ex_dy)
              and abs(dyaw - ex_dyaw) < TOL_YAW + 0.3 * abs(ex_dyaw))
        rows.append([name, round(dxb, 3), round(dyb, 3), round(dyaw, 3), dq, 'OK' if ok else 'FAIL'])
        print(f'{name:8s} dx_body={dxb:+.3f} dy_body={dyb:+.3f} dyaw={dyaw:+.3f} '
              f'wheel_dq={dq} -> {"OK" if ok else "FAIL"}', flush=True)

    with open(os.path.join(logdir, 'wheel_test.csv'), 'w', newline='', encoding='utf-8') as fh:
        wr = csv.writer(fh)
        wr.writerow(['phase', 'dx_body_m', 'dy_body_m', 'dyaw_rad', 'wheel_dq_rad', 'result'])
        wr.writerows(rows)
    print('=== КОНЕЦ ТЕСТА, лог: logs/wheel_test.csv ===')