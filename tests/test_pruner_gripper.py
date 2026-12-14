"""Pruebas del pruner (pinza B3 + OpenRB-150), sin hardware.

    python -m unittest tests/test_pruner_gripper.py        (desde la raíz del repositorio)
"""
import unittest

from splatsim.robots.pruner_gripper import (
    CAL_CURRENT_MAX, MAX_CLOSE_SEARCH, OPEN_TRAVEL, STOP_MARGIN, PrunerGripper,
)
from splatsim.robots.xl330_gripper import ALERT_BIT

START = 30000       # donde está el servo al conectar (multivuelta: puede ser cualquier valor)
STOP_AT = 33000     # tope de cierre (hoja contra el yunque) con closing_direction = +1


class FakePruner:
    """DynamixelSDK a nivel de registros, con un mecanismo: cada lectura de la posición avanza hacia
    el objetivo hasta `speed` pulsos si hay torque y la corriente pedida vence la fricción, sin pasar
    el tope de cierre. Entre stem_from y stem_to (un tallo) la fricción es stem_friction."""

    def __init__(self, position=START, closed_stop=STOP_AT, direction=1, friction=150, speed=200,
                 stem=None, stem_friction=0):
        self.t = {11: 3, 64: 0, 70: 0, 102: 0, 108: 0, 112: 0, 116: position, 126: 0, 128: 0, 132: position}
        self.closed_stop, self.direction = closed_stop, direction
        self.friction, self.speed = friction, speed
        self.stem, self.stem_friction = stem, stem_friction
        self.online = True
        self.goals = []
        self.torque_history = []

    def step(self):
        pos, goal = self.t[132], self.t[116]
        friction = self.friction
        if self.stem and min(self.stem) <= pos <= max(self.stem):
            friction = self.stem_friction
        moved = 0
        if self.t[64] and self.t[102] >= friction and goal != pos:
            moved = max(-self.speed, min(self.speed, goal - pos))
            new = pos + moved
            if (new - self.closed_stop) * self.direction > 0:
                new = self.closed_stop
            moved = new - pos
            self.t[132] = new
        self.t[128] = moved

    # PortHandler
    def openPort(self): return True
    def setBaudRate(self, b): return True
    def closePort(self): pass
    def getPortName(self): return "fake"

    # PacketHandler
    def _comm(self): return 0 if self.online else -3001
    def _err(self): return ALERT_BIT if self.t[70] else 0
    def ping(self, port, i): return 1200, self._comm(), 0

    def _read(self, port, i, addr):
        if addr == 132:
            self.step()
        return self.t.get(addr, 0), self._comm(), self._err()
    read1ByteTxRx = read2ByteTxRx = read4ByteTxRx = _read

    def _write(self, port, i, addr, value):
        if self.online:
            if addr == 116:
                value = value - (1 << 32) if value >= 1 << 31 else value
                self.goals.append(value)
            if addr == 64:
                self.torque_history.append(value)
            self.t[addr] = value
        return self._comm(), self._err()
    write1ByteTxRx = write2ByteTxRx = write4ByteTxRx = _write

    def readTxRx(self, port, i, addr, length):
        self.step()
        raw = (self.t[126] & 0xFFFF).to_bytes(2, "little") + (self.t[128] & 0xFFFFFFFF).to_bytes(4, "little") \
            + (self.t[132] & 0xFFFFFFFF).to_bytes(4, "little")
        return list(raw), self._comm(), self._err()

    def reboot(self, port, i):
        self.t[70] = 0
        self.t[64] = 0
        return self._comm(), 0


def make(servo, direction=1, **kw):
    return PrunerGripper(handlers=(servo, servo), closing_direction=direction, sleep=lambda s: None, **kw)


def run(p, servo, seconds, t0=0.0, dt=0.05):
    t = t0
    while t < t0 + seconds:
        if p._ready:            # como _loop()
            p._tick(t)
        t += dt
    return t


class TestHome(unittest.TestCase):
    def test_connecting_does_not_move(self):
        s = FakePruner()
        p = make(s)
        p.connect()
        p.command(1.0)
        run(p, s, 1.0)
        self.assertEqual(s.goals, [])
        self.assertFalse(s.torque_history)
        self.assertIn("not homed", p.problem)

    def test_without_direction_it_never_enables_torque(self):
        s = FakePruner()
        p = make(s, direction=None)
        self.assertIsNotNone(p.recover())
        self.assertIn("direction", p.problem)
        self.assertNotIn(1, s.torque_history)

    def test_home_finds_the_closing_stop_and_opens_the_design_travel(self):
        s = FakePruner()
        p = make(s)
        self.assertIsNone(p.recover())
        self.assertEqual(p.closed_position, STOP_AT - STOP_MARGIN)
        self.assertEqual(p.open_position, STOP_AT - OPEN_TRAVEL)
        # el home sube la corriente hasta CAL_CURRENT_MAX antes de declarar el tope
        self.assertTrue(p.calibrated)
        run(p, s, 5.0)
        self.assertEqual(s.t[132], p.open_position)
        self.assertAlmostEqual(p.get_state(), 0.0)

    def test_inverted_direction(self):
        s = FakePruner(closed_stop=START - 3000, direction=-1)
        p = make(s, direction=-1)
        self.assertIsNone(p.recover())
        self.assertEqual(p.closed_position, START - 3000 + STOP_MARGIN)
        self.assertEqual(p.open_position, START - 3000 + OPEN_TRAVEL)
        p.command(1.0)
        run(p, s, 5.0)
        self.assertEqual(s.t[132], p.closed_position)
        self.assertAlmostEqual(p.get_state(), 1.0)

    def test_never_turns_past_the_sector(self):
        s = FakePruner()
        p = make(s)
        p.recover()
        homing = list(s.goals)
        self.assertLessEqual(max(homing), START + MAX_CLOSE_SEARCH)
        self.assertGreaterEqual(min(homing), STOP_AT - OPEN_TRAVEL)
        for value in (1.5, -3.0, 0.0, 1.0):
            p.command(value)
            run(p, s, 5.0)
        working = s.goals[len(homing):]
        self.assertEqual(max(working), p.closed_position)
        self.assertEqual(min(working), p.open_position)

    def test_no_closing_stop_is_an_error_with_torque_off(self):
        s = FakePruner(closed_stop=START + 50000)
        p = make(s)
        self.assertIn("no closing stop", p.recover())
        self.assertFalse(p.calibrated)
        self.assertEqual(s.t[64], 0)
        self.assertLessEqual(max(s.goals), START + MAX_CLOSE_SEARCH)

    def test_jammed_mechanism(self):
        s = FakePruner(friction=CAL_CURRENT_MAX + 1)
        p = make(s)
        self.assertIsNotNone(p.recover())
        self.assertEqual(s.t[64], 0)

    def test_torque_off_cancels_homing(self):
        s = FakePruner()
        p = make(s)
        p._cancel.set()          # recover() limpia una cancelación vieja: se pide durante la búsqueda
        calls = []

        def sleep(_):
            calls.append(1)
            if len(calls) == 5:
                p._cancel.set()
        p._sleep = sleep
        self.assertIn("cancelled", p.recover())
        self.assertEqual(s.t[64], 0)


class TestCutting(unittest.TestCase):
    def homed(self, stem=None, stem_friction=0):
        s = FakePruner()
        p = make(s)
        p.recover()
        run(p, s, 5.0)
        s.stem, s.stem_friction = stem, stem_friction    # el tallo llega después del home
        return s, p

    def test_current_rises_through_a_stem(self):
        stem = (STOP_AT - 3000, STOP_AT - 2500)
        s, p = self.homed(stem=stem, stem_friction=900)
        p.command(1.0)
        run(p, s, 10.0, t0=10.0)
        self.assertEqual(s.t[132], p.closed_position)
        self.assertFalse(p.stalled)
        self.assertEqual(s.t[102], p.normal_current_ma)   # al llegar sostiene con la corriente normal
        p.command(0.0)
        run(p, s, 10.0, t0=20.0)
        self.assertEqual(s.t[102], p.normal_current_ma)

    def test_stops_pushing_when_not_even_max_current_cuts(self):
        stem = (STOP_AT - 3000, STOP_AT - 2500)
        s, p = self.homed(stem=stem, stem_friction=5000)
        p.command(1.0)
        run(p, s, 10.0, t0=10.0)
        self.assertTrue(p.stalled)
        stuck = s.t[132]
        self.assertEqual(s.goals[-1], stuck)
        self.assertEqual(s.t[102], p.normal_current_ma)
        s.stem = None            # el operador saca el tallo
        p.command(0.0)
        run(p, s, 10.0, t0=20.0)
        self.assertEqual(s.t[132], p.open_position)

    def test_cut_zone_slows_down_with_full_current(self):
        s = FakePruner()
        p = make(s, profile_velocity=240, cut_zone_start=0.6, cut_velocity=120)
        p.recover()
        run(p, s, 5.0)
        self.assertEqual(s.t[112], 240)
        seen = []
        p.command(1.0)
        t = 10.0
        while t < 20.0:
            if p._ready:
                p._tick(t)
            seen.append((p._state, s.t[112], s.t[102]))
            t += 0.05
        fast = [v for state, v, _ in seen if state < 0.55]
        zone = [(v, c) for state, v, c in seen if 0.65 < state < 0.95]
        self.assertTrue(fast and all(v == 240 for v in fast))
        self.assertTrue(zone and all(v == 120 and c == p.current_limit_ma for v, c in zone))
        self.assertEqual(s.t[132], p.closed_position)
        self.assertEqual(s.t[112], 240)                      # llegó: perfil normal
        self.assertEqual(s.t[102], p.normal_current_ma)      # y sostiene con poca corriente
        p.command(0.0)
        run(p, s, 10.0, t0=20.0)
        self.assertEqual(s.t[132], p.open_position)
        self.assertEqual(s.t[112], 240)

    def test_binary_threshold(self):
        s = FakePruner()
        p = make(s, binary_threshold=0.1)
        p.recover()
        p.command(0.05)
        self.assertEqual(p._target, 0.0)
        p.command(0.3)
        self.assertEqual(p._target, 1.0)

    def test_lost_usb_ignores_commands_until_recover(self):
        s, p = self.homed()
        s.online = False
        run(p, s, 1.0, t0=10.0)
        self.assertIn("no response", p.problem)
        s.online = True
        n = len(s.goals)
        p.command(1.0)
        run(p, s, 1.0, t0=12.0)
        self.assertEqual(len(s.goals), n)


if __name__ == "__main__":
    unittest.main()
