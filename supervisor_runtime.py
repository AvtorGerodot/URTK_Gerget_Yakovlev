# -*- coding: utf-8 -*-
"""Исполнитель супервизора ДЭС для контроллера Webots."""
import json


class SupervisorViolation(RuntimeError):
    pass


class Supervisor:
    def __init__(self, path):
        with open(path, encoding='utf-8') as fh:
            t = json.load(fh)
        self.states = {s['id']: s for s in t['states']}
        self.uc = set(t['uncontrollable'])
        self.uo = set(t['unobservable'])
        self.initial = t['initial']
        self.state = self.initial
        self.log = []

    def reset_cycle(self):
        """Сброс супервизора в начальное состояние перед следующей коробкой."""
        self.state = self.initial
        self.log.append(('reset', self.state))

    def allowed(self, event):
        ok = event in self.states[self.state]['enabled_controllable']
        if not ok:
            self.log.append(('denied', self.state, event))
        return ok

    def observe(self, event):
        if event in self.uo:
            raise ValueError(f'Событие {event} объявлено ненаблюдаемым')
        nxt = self.states[self.state]['next'].get(event)
        if nxt is None:
            raise SupervisorViolation(
                f'Событие {event} невозможно в состоянии {self.state} {self.states[self.state]["plant"]}'
            )
        self.log.append(('event', self.state, event, nxt))
        self.state = nxt

    def plant_state(self):
        return self.states[self.state]['plant']