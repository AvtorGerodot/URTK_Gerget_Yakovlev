# -*- coding: utf-8 -*-
"""ДЭС-модель мобильного манипулятора youBot с чтением QR-кодов и синтез супервизора.

Запуск: python3 des_youbot.py
Создаёт: supervisor_youbot.json
"""
from collections import deque
import json
from pathlib import Path


class DES:
    """Детерминированный автомат-генератор G = (X, Sigma, f, x0, Xm)."""

    def __init__(self, name, sigma, trans, x0, xm):
        self.name = name
        self.sigma = set(sigma)
        self.f = dict(trans)          # (x, e) -> x'
        self.x0 = x0
        self.xm = set(xm)
        self.X = {x0} | {x for x, _ in self.f} | set(self.f.values())

    def active(self, x):
        return {e for (y, e) in self.f if y == x}


def parallel(*gs):
    """Параллельная композиция автоматов (только достижимая часть)."""
    sigma = set().union(*[g.sigma for g in gs])
    x0 = tuple(g.x0 for g in gs)
    trans = {}
    seen = {x0}
    q = deque([x0])
    while q:
        x = q.popleft()
        for e in sorted(sigma):
            nxt = []
            ok = True
            for g, xi in zip(gs, x):
                if e in g.sigma:
                    if (xi, e) not in g.f:
                        ok = False
                        break
                    nxt.append(g.f[(xi, e)])
                else:
                    nxt.append(xi)
            if not ok:
                continue
            y = tuple(nxt)
            trans[(x, e)] = y
            if y not in seen:
                seen.add(y)
                q.append(y)
    xm = {x for x in seen if all(xi in g.xm for g, xi in zip(gs, x))}
    return DES('||'.join(g.name for g in gs), sigma, trans, x0, xm), seen


def coaccessible(states, trans, xm):
    back = {}
    for (x, e), y in trans.items():
        if x in states and y in states:
            back.setdefault(y, set()).add(x)
    co = {s for s in xm if s in states}
    q = deque(co)
    while q:
        y = q.popleft()
        for x in back.get(y, ()):
            if x not in co:
                co.add(x)
                q.append(x)
    return co


def accessible(states, trans, x0):
    if x0 not in states:
        return set()
    fw = {}
    for (x, e), y in trans.items():
        if x in states and y in states:
            fw.setdefault(x, set()).add(y)
    ac = {x0}
    q = deque([x0])
    while q:
        x = q.popleft()
        for y in fw.get(x, ()):
            if y not in ac:
                ac.add(y)
                q.append(y)
    return ac


def nonblocking(g, states):
    co = coaccessible(states, g.f, g.xm)
    bad = states - co
    return (not bad), bad


def trace_to(g, target_set):
    prev = {g.x0: None}
    q = deque([g.x0])
    while q:
        x = q.popleft()
        if x in target_set:
            path = []
            while prev[x] is not None:
                x, e = prev[x]
                path.append(e)
            return list(reversed(path))
        for (y, e), z in sorted(g.f.items()):
            if y == x and z not in prev:
                prev[z] = (x, e)
                q.append(z)
    return None


def supcon(plant, specs, sigma_uc):
    """Супремальный управляемый и неблокирующий подъязык (алгоритм 3.1)."""
    h, states = parallel(plant, *specs)
    h_states = set(states)
    log = []
    it = 0
    while True:
        it += 1
        bad_ctrl = set()
        for x in h_states:
            gx = x[0]
            for e in sigma_uc:
                if (gx, e) in plant.f:
                    y = h.f.get((x, e))
                    if y is None or y not in h_states:
                        bad_ctrl.add(x)
                        break
        h_states -= bad_ctrl
        co = coaccessible(h_states, h.f, h.xm)
        ac = accessible(co, h.f, h.x0)
        removed_block = h_states - ac
        new_states = ac
        log.append((it, len(bad_ctrl), len(removed_block), bad_ctrl))
        if new_states == h_states and not bad_ctrl:
            break
        h_states = new_states
        if not h_states:
            break
    return h_states, h, log


# События подтверждения выдаются после измерений в симуляторе.
UC = {
    'b_arrive', 'b_block', 'a_reached', 'a_presented', 'a_on_tray',
    'a_at_tray', 'a_at_target', 'a_stowed', 'g_ok', 'g_on_tray',
    'g_loaded', 'g_placed', 'v_qr_ok', 'mission_failed',
}
UO = set()
CYCLE = (
    'b_go_table', 'b_arrive',
    'a_reach', 'a_reached', 'g_close', 'g_ok',
    'a_present', 'a_presented', 'v_qr_ok',
    'a_to_tray', 'a_on_tray', 'g_release_tray', 'g_on_tray', 'a_stow', 'a_stowed',
    'b_go_deliver', 'b_arrive',
    'a_from_tray', 'a_at_tray', 'g_reload', 'g_loaded',
    'a_to_target', 'a_at_target', 'g_put', 'g_placed', 'a_stow', 'a_stowed',
    'b_go_home', 'b_arrive',
)


def automaton(name, initial, marked, edges):
    transitions = {(source, event): target for source, event, target in edges}
    states = {initial} | {source for source, _, _ in edges} | {target for _, _, target in edges}
    transitions.update({(state, 'mission_failed'): 'Fault' for state in states})
    return DES(name, {event for _, event in transitions}, transitions, initial, [*marked, 'Fault'])


def plant_components():
    base = automaton('Base', 'H', ['H'], [
        ('H', 'b_go_table', 'mT'), ('T', 'b_go_deliver', 'mD'), ('D', 'b_go_home', 'mH'),
        *[(f'm{pose}', 'b_arrive', pose) for pose in 'TDH'],
        *[(f'm{pose}', 'b_block', f's{pose}') for pose in 'TDH'],
        *[(f's{pose}', 'b_replan', f'm{pose}') for pose in 'TDH'],
    ])
    arm = automaton('Arm', 'S', ['S'], [
        ('S', 'a_reach', 'Reaching'), ('Reaching', 'a_reached', 'Pickup'),
        ('Pickup', 'a_present', 'Presenting'), ('Presenting', 'a_presented', 'Camera'),
        ('Camera', 'a_to_tray', 'Loading'), ('Loading', 'a_on_tray', 'Tray'),
        ('S', 'a_from_tray', 'Reloading'), ('Reloading', 'a_at_tray', 'Tray'),
        ('Tray', 'a_to_target', 'Unloading'), ('Unloading', 'a_at_target', 'Drop'),
        ('Tray', 'a_stow', 'Stowing'), ('Drop', 'a_stow', 'Stowing'),
        ('Stowing', 'a_stowed', 'S'),
    ])
    grip = automaton('Grip', 'Open', ['Open'], [
        ('Open', 'g_close', 'Closing'), ('Closing', 'g_ok', 'Held'),
        ('Held', 'g_release_tray', 'ReleasingTray'), ('ReleasingTray', 'g_on_tray', 'Open'),
        ('Open', 'g_reload', 'Reloading'), ('Reloading', 'g_loaded', 'Held'),
        ('Held', 'g_put', 'ReleasingTable'), ('ReleasingTable', 'g_placed', 'Open'),
    ])
    vision = automaton('VisionQR', 'Waiting', ['Decoded'], [
        ('Waiting', 'a_presented', 'Presented'), ('Presented', 'v_qr_ok', 'Decoded'),
    ])
    box = automaton('Object', 'OnPickupTable', ['Delivered'], [
        ('OnPickupTable', 'g_ok', 'InGripper'),
        ('InGripper', 'g_on_tray', 'OnTray'),
        ('OnTray', 'g_loaded', 'InGripperAgain'),
        ('InGripperAgain', 'g_placed', 'Delivered'),
    ])
    return base, arm, grip, vision, box


def spec_sequence():
    """Взаимно исключает операции базы и руки и допускает раздельные подтверждения."""
    edges = [(step, event, step + 1) for step, event in enumerate(CYCLE)]
    for step, event in enumerate(CYCLE):
        if event == 'b_arrive':
            stopped = f'stopped_{step}'
            edges.extend([(step, 'b_block', stopped), (stopped, 'b_replan', step)])
    return automaton('Mission', 0, [len(CYCLE)], edges)


def restrict(h, hs):
    t = {(x, e): y for (x, e), y in h.f.items() if x in hs and y in hs}
    return DES('S', h.sigma, t, h.x0, {x for x in h.xm if x in hs})


def export_supervisor(sup, path):
    states = sorted({sup.x0} | {x for x, _ in sup.f} | set(sup.f.values()), key=str)
    idx = {x: i for i, x in enumerate(states)}
    table = {
        'initial': idx[sup.x0],
        'uncontrollable': sorted(UC),
        'unobservable': sorted(UO),
        'states': []
    }
    for x in states:
        tr = {e: idx[y] for (z, e), y in sorted(sup.f.items()) if z == x}
        table['states'].append({
            'id': idx[x],
            'plant': list(x[0]),
            'marked': x in sup.xm,
            'next': tr,
            'enabled_controllable': sorted(e for e in tr if e not in UC),
        })
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(table, fh, ensure_ascii=False, indent=1)


def main():
    plant, states = parallel(*plant_components())
    print(f'Объект: {len(states)} состояний, {len(plant.f)} переходов')
    retained, constrained, iterations = supcon(plant, [spec_sequence()], UC)
    if not retained:
        raise RuntimeError('Синтез дал пустой супервизор')
    supervisor = restrict(constrained, retained)
    delivered = {state for state in supervisor.xm if state[0][4] == 'Delivered'}
    trace = trace_to(supervisor, delivered)
    if trace != list(CYCLE) or not nonblocking(supervisor, retained)[0]:
        raise RuntimeError('Супервизор не пропускает штатный неблокирующий цикл')
    print(f'Супервизор: {len(retained)} состояний, {len(supervisor.f)} переходов')
    print('Цикл:', ' -> '.join(trace))
    export_supervisor(supervisor, Path(__file__).with_name('supervisor_youbot.json'))


if __name__ == '__main__':
    main()
