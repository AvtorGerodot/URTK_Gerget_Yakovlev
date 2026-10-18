# -*- coding: utf-8 -*-
"""ДЭС-модель мобильного манипулятора youBot с чтением QR-кодов и синтез супервизора.

Запуск: python3 des_youbot.py
Создаёт: supervisor_youbot.json и des_youbot_results.json
"""
from collections import deque
import json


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


# ================================================================
# АЛФАВИТ И МОДЕЛЬ ОБЪЕКТА (5 КОМПОНЕНТОВ)
# ================================================================
UC = {
    'b_arrive', 'b_block',
    'a_reached', 'a_stowed',
    'g_ok', 'g_miss', 'g_slip',
    'v_detect', 'v_qr_ok', 'v_lost'
}
UO = {'g_slip'}
GO = ['b_go_table', 'b_go_deliver', 'b_go_home']


def plant_components(with_giveup=True):
    # 1. Платформа (Base):
    #    H - старт в комнате, T - стол погрузки в комнате, D - внешний стол доставки
    base = DES(
        'Base',
        GO + ['b_arrive', 'b_block', 'b_replan', 'g_ok', 'g_put'],
        {
            ('H', 'b_go_table'): 'mT',
            ('D', 'b_go_table'): 'mT',
            ('T', 'b_go_table'): 'mT',
            ('T', 'b_go_deliver'): 'mD',
            ('T', 'b_go_home'): 'mH',
            ('D', 'b_go_home'): 'mH',
            ('mT', 'b_arrive'): 'T',
            ('mD', 'b_arrive'): 'D',
            ('mH', 'b_arrive'): 'H',
            ('mT', 'b_block'): 'sT',
            ('mD', 'b_block'): 'sD',
            ('mH', 'b_block'): 'sH',
            ('sT', 'b_replan'): 'mT',
            ('sD', 'b_replan'): 'mD',
            ('sH', 'b_replan'): 'mH',
            ('T', 'g_ok'): 'T',
            ('D', 'g_put'): 'D',
        },
        'H',
        ['H']
    )

    # 2. Манипулятор (Arm):
    #    S - сложен, R - выдвигается, X - выдвинут, W - складывается
    arm = DES(
        'Arm',
        ['a_reach', 'a_reached', 'a_stow', 'a_stowed', 'g_ok', 'g_put'],
        {
            ('S', 'a_reach'): 'R',
            ('R', 'a_reached'): 'X',
            ('X', 'a_stow'): 'W',
            ('W', 'a_stowed'): 'S',
            ('X', 'g_ok'): 'X',
            ('X', 'g_put'): 'X',
        },
        'S',
        ['S']
    )

    # 3. Схват (Grip):
    #    O - открыт, C - закрывается, D - держит коробку
    grip = DES(
        'Grip',
        ['g_close', 'g_ok', 'g_miss', 'g_put', 'g_slip'],
        {
            ('O', 'g_close'): 'C',
            ('C', 'g_ok'): 'D',
            ('C', 'g_miss'): 'O',
            ('D', 'g_put'): 'O',
            ('D', 'g_slip'): 'O',
        },
        'O',
        ['O']
    )

    # 4. Зрение и декодер QR-кода (VisionQR):
    #    Sr - поиск коробки, F - коробка видна, Q - QR декодирован (координаты в памяти)
    vis = DES(
        'VisionQR',
        ['v_detect', 'v_qr_ok', 'v_lost'],
        {
            ('Sr', 'v_detect'): 'F',
            ('F', 'v_qr_ok'): 'Q',
            ('F', 'v_lost'): 'Sr',
            ('Q', 'v_lost'): 'Sr',
        },
        'Sr',
        ['Sr', 'F', 'Q']
    )

    # 5. Коробка (Object):
    #    Tb - на входном столе, Hn - в захвате, Fl - на полу, Bx - доставлена, Un - отказ
    obj_t = {
        ('Tb', 'g_ok'): 'Hn',
        ('Hn', 'g_slip'): 'Fl',
        ('Hn', 'g_put'): 'Bx',
    }
    obj_sigma = ['g_ok', 'g_slip', 'g_put']
    if with_giveup:
        obj_t[('Fl', 'o_giveup')] = 'Un'
        obj_sigma.append('o_giveup')
    obj = DES('Object', obj_sigma, obj_t, 'Tb', ['Bx', 'Un'])

    return base, arm, grip, vis, obj


# ================================================================
# СПЕЦИФИКАЦИИ БЕЗОПАСНОСТИ И ПОСЛЕДОВАТЕЛЬНОСТИ (E1, E2, E3, E5, E6)
# ================================================================
def spec_motion():
    """E1 (R1): Манипулятор не движется при движении платформы - и наоборот."""
    t = {}
    for e in GO:
        t[('Free', e)] = 'Base'
    t[('Base', 'b_arrive')] = 'Free'
    t[('Base', 'b_block')] = 'Base'
    t[('Base', 'b_replan')] = 'Base'
    for e in ('a_reach', 'a_stow'):
        t[('Free', e)] = 'Arm'
    for e in ('a_reached', 'a_stowed'):
        t[('Arm', e)] = 'Free'
    return DES(
        'E1',
        GO + ['b_arrive', 'b_block', 'b_replan', 'a_reach', 'a_reached', 'a_stow', 'a_stowed'],
        t,
        'Free',
        ['Free', 'Base', 'Arm']
    )


def spec_posture():
    """E2: Платформа трогается только со сложенным манипулятором."""
    t = {('In', 'a_reach'): 'Out', ('Out', 'a_stowed'): 'In'}
    for e in GO:
        t[('In', e)] = 'In'
    return DES('E2', GO + ['a_reach', 'a_stowed'], t, 'In', ['In', 'Out'])


def spec_seen_qr():
    """E3: Захват закрывается (g_close) только когда коробка обнаружена и её QR-код прочитан (v_qr_ok)."""
    return DES(
        'E3',
        ['v_qr_ok', 'v_lost', 'g_close'],
        {
            ('N', 'v_qr_ok'): 'Y',
            ('Y', 'v_qr_ok'): 'Y',
            ('Y', 'v_lost'): 'N',
            ('N', 'v_lost'): 'N',
            ('Y', 'g_close'): 'Y',
        },
        'N',
        ['N', 'Y']
    )


def spec_close_extended():
    """E5: Захват закрывается только при выдвинутом манипуляторе."""
    return DES(
        'E5',
        ['a_reached', 'a_stow', 'g_close'],
        {('Nx', 'a_reached'): 'Ex', ('Ex', 'a_stow'): 'Nx', ('Ex', 'g_close'): 'Ex'},
        'Nx',
        ['Nx', 'Ex']
    )


def spec_qr_memory():
    """E6: Выезд на доставку (b_go_deliver) разрешён только после чтения QR-кода (v_qr_ok)."""
    return DES(
        'E6',
        ['v_qr_ok', 'b_go_deliver', 'g_put'],
        {
            ('WaitQR', 'v_qr_ok'): 'HasCoords',
            ('HasCoords', 'v_qr_ok'): 'HasCoords',
            ('HasCoords', 'b_go_deliver'): 'HasCoords',
            ('HasCoords', 'g_put'): 'WaitQR',
            ('WaitQR', 'g_put'): 'WaitQR',
        },
        'WaitQR',
        ['WaitQR', 'HasCoords']
    )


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
    print('=' * 72)
    print('1. Композиция объекта G без события o_giveup')
    comps0 = plant_components(with_giveup=False)
    for c in comps0:
        print('   %-10s |X| = %d, |Sigma| = %d' % (c.name, len(c.X), len(c.sigma)))
    g0, st0 = parallel(*comps0)
    nb0, bad0 = nonblocking(g0, st0)
    print('   Достижимо: %d, переходов: %d, неблокирующий: %s (блокирующих: %d)' % (
        len(st0), len(g0.f), nb0, len(bad0)))

    print('=' * 72)
    print('2. Композиция объекта G с событием o_giveup и чтением QR-кода')
    comps = plant_components(with_giveup=True)
    g, st = parallel(*comps)
    nb, bad = nonblocking(g, st)
    print('   Достижимо: %d, переходов: %d, неблокирующий: %s' % (len(st), len(g.f), nb))

    print('=' * 72)
    print('3. Монолитный синтез супервизора по спецификациям E1, E2, E3, E5, E6')
    specs = [spec_motion(), spec_posture(), spec_seen_qr(), spec_close_extended(), spec_qr_memory()]
    hs, h, log = supcon(g, specs, UC)
    for it, nbad, nblk, _ in log:
        print('   Итерация %d: удалено по управляемости %d, по блокировке %d' % (it, nbad, nblk))
    sup = restrict(h, hs)
    delivered = trace_to(sup, {x for x in sup.xm if x[0][4] == 'Bx'})
    print('   Супервизор: %d состояний, %d переходов' % (len(hs), len(sup.f)))
    print('   Кратчайшая успешная миссия доставки 1 коробки (%d событий):' % len(delivered))
    print('     ', ' -> '.join(delivered))

    export_supervisor(sup, 'supervisor_youbot.json')
    print('   Таблица супервизора записана в supervisor_youbot.json')


if __name__ == '__main__':
    main()