"""Pruner real: la pinza de corte B3 (XL330-M288 con tres etapas de engranajes, razón 8.44) detrás de
una OpenRB-150 que corre el ejemplo usb_to_dynamixel de ROBOTIS (paso directo USB <-> bus).

Reemplaza al gripper como XL330Gripper (mismo bus, mismo hilo y misma convención: 0 = abierto,
1 = cerrado), con lo que cambia el mecanismo. La lógica viene de ~/Arduino/pinza_dynamixel_Maximo_v4
(adaptado a su vez de umi/real_world/pruner_driver.py de RoboHarvest, github.com/chjohnkim/roboharvest):

  - El recorrido son 788° de servo (más de dos vueltas) y el servo pierde la cuenta de vueltas al
    reiniciarse o quedarse sin alimentación, así que las posiciones no se guardan: home() las busca.
    Cierra despacio y con poca corriente hasta el tope (la hoja contra el yunque) y abre
    open_travel desde ahí sin buscar un tope de apertura. El sector dentado solo tiene ~84° de
    servo de sobra a cada lado: ninguna búsqueda ni comando gira más allá.
  - El sentido de cierre se confirma una vez con scripts/xarm5/robot/pruner.py direction (un toque de 10°)
    y queda en la config: al revés, buscar el tope de cierre sacaría el piñón del sector.
  - Conectar no mueve la hoja. home() lo pide el operador (Recover en el panel, o el script), como
    Enable arm en el brazo. Torque off cancela un home en curso.
  - Al cortar, si no avanza sube la corriente de a current_step_ma hasta current_limit_ma; solo si
    ni así avanza en stall_seconds deja de empujar hasta recibir un comando distinto.
  - binary_threshold (opcional): como RoboHarvest, bajo el umbral abre del todo y desde él cierra
    del todo. None = sigue el valor continuo, como el gripper del sim.
"""
import threading
import time

from splatsim.robots.xl330_gripper import (
    ADDR_GOAL_CURRENT, ADDR_GOAL_POSITION, ADDR_HARDWARE_ERROR, ADDR_OPERATING_MODE,
    ADDR_PROFILE_ACCELERATION, ADDR_PROFILE_VELOCITY, ADDR_TORQUE_ENABLE, MAX_CURRENT_MA,
    MODE_CURRENT_BASED_POSITION, POSITION_TOLERANCE, STALL_VELOCITY, TICKS_PER_TURN,
    GripperError, XL330Gripper,
)

# Recorridos de la pinza B3, en pulsos (4096 = 360°), los mismos del sketch v4
DESIGN_TRAVEL = 8966        # 788°: de cerrada a abierta del todo
OPEN_TRAVEL = 8716          # 766°: lo que abre desde el tope de cierre (22° menos que el diseño)
MAX_CLOSE_SEARCH = 9386     # 825°: lo más que gira buscando el tope de cierre
DIRECTION_TOUCH = 114       # 10°: toque de prueba del sentido (cabe en el margen del sector)
STOP_MARGIN = 15            # cerrada y abierta quedan este tanto antes de los topes
MIN_TRAVEL = 100            # menos que esto al abrir: mecanismo trabado

# Búsqueda de topes: avanza a pasos cortos; si no avanza, sube la corriente hasta CAL_CURRENT_MAX
CAL_CURRENT_START = 100
CAL_CURRENT_MAX = 400
CAL_CURRENT_STEP = 50
CAL_VELOCITY = 60           # 0.229 rpm: 13.7 rpm al buscar el tope de cierre (era 30, 6.9 rpm)
CAL_STEP = 120              # pulsos que se adelanta el objetivo en cada muestra (800 pulsos/s)
# Al abrir desde el tope ya se sabe cuánto falta: va más rápido, con la misma detección de un tope
CAL_OPEN_VELOCITY = 120     # 27.5 rpm
CAL_OPEN_STEP = 240         # 1600 pulsos/s: ~5.5 s los 766° de open_travel
CAL_SAMPLE = 0.15           # s
CAL_TIMEOUT = 60.0          # s por búsqueda (~12 s el recorrido completo al cerrar)
ADVANCE = 3                 # pulsos por muestra para considerar que avanza

STOP, LIMIT = "stop", "limit"


def degrees(pulses: int) -> str:
    return f"{abs(pulses) * 360 / TICKS_PER_TURN:.0f} deg"


class PrunerGripper(XL330Gripper):
    RECOVER_HINT = ("Reconnects, reboots the servo if it has an error, and homes the pruner: closes "
                    "slowly to the stop, then opens (~30 s). Torque off cancels it")

    def __init__(self, port: str = "auto", dxl_id: int = 1, baudrate: int = 57600,
                 closing_direction: int | None = None, open_travel: int = OPEN_TRAVEL,
                 max_close_search: int = MAX_CLOSE_SEARCH, normal_current_ma: int = 200,
                 current_limit_ma: int = MAX_CURRENT_MA, current_step_ma: int = 100,
                 profile_velocity: int = 120, profile_acceleration: int = 30,
                 escalate_seconds: float = 0.3, stall_seconds: float = 0.8,
                 binary_threshold: float | None = None, cut_zone_start: float | None = None,
                 cut_velocity: int | None = None, hz: float = 30.0, handlers=None,
                 sleep=time.sleep):
        """closing_direction: +1/-1, el sentido de giro del servo que cierra la pinza (None = sin
        confirmar: no hace home). profile_velocity: 0.229 rpm (120 = 27 rpm, ~5 s el recorrido).
        cut_zone_start: fracción del cierre (0 abierta, 1 cerrada) desde la que la hoja puede estar
        cortando: al cerrar y pasarla, el perfil baja a cut_velocity (None = el mismo) y la corriente
        salta a current_limit_ma sin esperar a que se trabe. None = sin zona de corte.
        handlers, sleep: para las pruebas sin hardware."""
        super().__init__(port=port, dxl_id=dxl_id, baudrate=baudrate,
                         current_limit_ma=current_limit_ma, profile_velocity=profile_velocity,
                         profile_acceleration=profile_acceleration, stall_seconds=stall_seconds,
                         hz=hz, handlers=handlers)
        self.closing_direction = closing_direction
        self.open_travel = int(open_travel)
        self.max_close_search = int(max_close_search)
        self.normal_current_ma = min(int(normal_current_ma), self.current_limit_ma)
        self.current_step_ma = int(current_step_ma)
        self.escalate_seconds = escalate_seconds
        self.binary_threshold = binary_threshold
        self.cut_zone_start = cut_zone_start
        self.cut_velocity = cut_velocity
        self._in_cut_zone = False
        self._sleep = sleep
        self._cancel = threading.Event()
        self._current_now = self.normal_current_ma
        self._problem = self._not_ready_reason()

    @classmethod
    def from_config(cls, cfg: dict) -> "PrunerGripper":
        keys = ("port", "dxl_id", "baudrate", "closing_direction", "open_travel", "max_close_search",
                "normal_current_ma", "current_limit_ma", "current_step_ma", "profile_velocity",
                "profile_acceleration", "escalate_seconds", "stall_seconds", "binary_threshold",
                "cut_zone_start", "cut_velocity")
        return cls(**{k: cfg[k] for k in keys if cfg.get(k) is not None})

    def _not_ready_reason(self) -> str:
        if self.closing_direction not in (1, -1):
            return "closing direction not confirmed: run scripts/xarm5/robot/pruner.py direction"
        return "not homed: press Recover"

    # ── interfaz ─────────────────────────────────────────────────────────────
    @property
    def calibrated(self) -> bool:
        """Con home hecho en esta conexión (las posiciones no sobreviven a un reinicio del servo)."""
        return self.open_position is not None and self.closed_position is not None

    def command(self, value: float) -> None:
        if self.binary_threshold is not None:
            try:
                value = 0.0 if float(value) < self.binary_threshold else 1.0
            except (TypeError, ValueError):
                return
        super().command(value)

    # ── ciclo de vida ────────────────────────────────────────────────────────
    def start(self) -> None:
        """Conecta (sin mover nada) y lanza el hilo; los comandos se ignoran hasta el primer home."""
        with self._bus_lock:
            try:
                self.connect()
            except GripperError as e:
                self._problem = str(e)
        print(f"[Pruner] {self._problem}")
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._cancel.set()
        super().close()

    def torque_off(self) -> None:
        self._cancel.set()       # antes del lock: un home en curso lo tiene tomado
        super().torque_off()

    def recover(self) -> str | None:
        """Reconecta, reinicia el servo si tiene un error y hace home; al terminar abre. Devuelve el
        problema si no se pudo (y deja el torque apagado)."""
        self._cancel.clear()
        with self._bus_lock:
            self._ready = False
            self._target = None
            self.open_position = self.closed_position = None
            try:
                if self.closing_direction not in (1, -1):
                    raise GripperError(self._not_ready_reason())
                self.connect()
                if self._read(ADDR_HARDWARE_ERROR, 1):
                    self._reboot()
                self.home()
            except GripperError as e:
                self._problem = str(e)
                self.open_position = self.closed_position = None
                self._torque_off_quietly()
            else:
                self._problem = None
                self._ready = True
                self._target = 0.0     # el hilo termina de abrir, con la corriente normal
            print(f"[Pruner] {self._problem or 'homed: opening'}")
            return self._problem

    def _torque_off_quietly(self) -> None:
        if self._port_handler is not None:
            try:
                self._write(ADDR_TORQUE_ENABLE, 1, 0)
            except GripperError:
                pass

    # ── home ─────────────────────────────────────────────────────────────────
    def configure(self, velocity: int, current_ma: int) -> None:
        """Modo 5 (posición multivuelta con límite de corriente), torque encendido y objetivo en la
        posición actual. Cambiar de modo reinicia los perfiles, por eso van después."""
        self._write(ADDR_TORQUE_ENABLE, 1, 0)
        if self._read(ADDR_OPERATING_MODE, 1) != MODE_CURRENT_BASED_POSITION:  # EEPROM: solo si cambia
            self._write(ADDR_OPERATING_MODE, 1, MODE_CURRENT_BASED_POSITION)
        self._set_current(current_ma)
        self._write(ADDR_PROFILE_ACCELERATION, 4, self.profile_acceleration)
        self._write(ADDR_PROFILE_VELOCITY, 4, velocity)
        self._sync_to_present()
        self._write(ADDR_TORQUE_ENABLE, 1, 1)
        self._sync_to_present()

    def home(self) -> None:
        """Busca el tope de cierre y abre open_travel desde él (sketch v4, comando K)."""
        d = self.closing_direction
        with self._bus_lock:
            self.configure(CAL_VELOCITY, CAL_CURRENT_START)
            result, closed_stop = self._search(d, self.max_close_search)
            if result == LIMIT:
                raise GripperError(f"no closing stop within {degrees(self.max_close_search)} of servo: "
                                   "check that the pinion meshes with the sector")
            self._write(ADDR_PROFILE_VELOCITY, 4, CAL_OPEN_VELOCITY)
            result, open_end = self._search(-d, self.open_travel, CAL_OPEN_STEP)
            travel = abs(closed_stop - open_end)
            if travel < MIN_TRAVEL:
                raise GripperError(f"barely opened ({degrees(travel)}): jammed mechanism or too little "
                                   "current; try it by hand with the torque off")
            self.closed_position = closed_stop - d * STOP_MARGIN
            if result == STOP:
                self.open_position = open_end + d * STOP_MARGIN
                print(f"[Pruner] warning: hit a stop while opening after {degrees(travel)} "
                      f"(design {degrees(self.open_travel)}): check nothing rubs")
            else:
                self.open_position = closed_stop - d * self.open_travel
            self._write(ADDR_PROFILE_VELOCITY, 4, self.profile_velocity)
            self._set_current(self.normal_current_ma)
            self._sync_to_present()
            self._sent = None
            self._hold_request = False
            self._in_cut_zone = False
            self._stall_since = None
            self._failures = 0
            self.stalled = False
        print(f"[Pruner] open {self.open_position}, closed {self.closed_position}: "
              f"travel {degrees(self.closed_position - self.open_position)}")

    def _search(self, direction: int, max_travel: int, step: int = CAL_STEP) -> tuple[str, int]:
        """Avanza a pasos cortos hasta no poder seguir, subiendo la corriente cada vez que no avanza;
        sin avanzar a CAL_CURRENT_MAX es un tope (STOP). El objetivo nunca pasa de
        inicio + direction * max_travel; llegar ahí es LIMIT. Devuelve también dónde quedó."""
        current = CAL_CURRENT_START
        self._set_current(current)
        start = self.read_raw_position()
        end = start + direction * max_travel
        previous = start
        t0 = time.monotonic()
        while time.monotonic() - t0 < CAL_TIMEOUT:
            goal = previous + direction * step
            if (goal - end) * direction > 0:
                goal = end
            self._write(ADDR_GOAL_POSITION, 4, goal)
            self._sleep(CAL_SAMPLE)
            if self._cancel.is_set():
                raise GripperError("homing cancelled")
            if self._read(ADDR_HARDWARE_ERROR, 1):
                raise GripperError(self._describe_hardware_error())
            now = self.read_raw_position()
            if abs(now - start) >= max_travel - POSITION_TOLERANCE:
                self._release(now)
                return LIMIT, now
            if (now - previous) * direction >= ADVANCE:
                previous = now
                continue
            previous = now
            current += CAL_CURRENT_STEP
            if current > CAL_CURRENT_MAX:
                self._release(now)
                return STOP, now
            self._set_current(current)
        now = self.read_raw_position()
        self._release(now)
        return LIMIT, now

    def touch(self, direction: int, pulses: int = DIRECTION_TOUCH) -> int:
        """Gira como mucho `pulses` con poca corriente y devuelve cuánto avanzó (prueba de sentido)."""
        with self._bus_lock:
            start = self.read_raw_position()
            self._set_current(CAL_CURRENT_MAX)
            self._write(ADDR_GOAL_POSITION, 4, start + direction * pulses)
            self._sleep(1.2)
            now = self.read_raw_position()
            self._release(now)
            return abs(now - start)

    def _release(self, present: int) -> None:
        """Deja de empujar: el objetivo pasa a ser donde está."""
        self._write(ADDR_GOAL_POSITION, 4, present)
        self._goal = present

    def _set_current(self, current_ma: int) -> None:
        self._current_now = int(current_ma)
        self._write(ADDR_GOAL_CURRENT, 2, self._current_now)

    # ── hilo (multivuelta: sin el ajuste de vuelta del XL330) ────────────────
    def _sync_to_present(self) -> None:
        present = self.read_raw_position()
        self._turn = 0
        self._write(ADDR_GOAL_POSITION, 4, present)
        self._goal = present
        self.position = present
        if self.calibrated:
            self._state = self._fraction(present)

    def _write_goal(self, ticks: int) -> None:
        self._leave_cut_zone()                            # el perfil rápido antes del objetivo nuevo
        super()._write_goal(ticks)
        if self._current_now != self.normal_current_ma:   # cada objetivo nuevo parte con poca fuerza
            self._set_current(self.normal_current_ma)

    def _update_cut_zone(self, present: int) -> None:
        """Cerrando y ya en la zona de corte: perfil cut_velocity y toda la corriente (la fuerza en el
        tallo la pone la corriente; el perfil más lento cuida los engranajes al topar). Al llegar o al
        recibir otro objetivo vuelve al perfil y la corriente normales."""
        if self.cut_zone_start is None or not self.calibrated:
            return
        pushing = abs(self._goal + self._turn - present) > POSITION_TOLERANCE
        closing = self._sent is not None and self._sent > self._state
        if self._in_cut_zone:
            if not pushing:
                self._leave_cut_zone()
            return
        if pushing and closing and self._state >= self.cut_zone_start:
            self._in_cut_zone = True
            if self.cut_velocity is not None:
                self._write(ADDR_PROFILE_VELOCITY, 4, int(self.cut_velocity))
                self._write(ADDR_GOAL_POSITION, 4, self._goal + self._turn)   # aplica el perfil nuevo
            self._set_current(self.current_limit_ma)

    def _leave_cut_zone(self) -> None:
        if not self._in_cut_zone:
            return
        self._in_cut_zone = False
        if self.cut_velocity is not None:
            self._write(ADDR_PROFILE_VELOCITY, 4, self.profile_velocity)

    def _watch_stall(self, now: float, present: int, velocity: int) -> None:
        """Sin avanzar: sube la corriente cada escalate_seconds; ya en current_limit_ma, tras
        stall_seconds deja de empujar."""
        if self.stalled:
            return
        self._update_cut_zone(present)
        pushing = abs(self._goal + self._turn - present) > POSITION_TOLERANCE
        if not pushing and self._current_now != self.normal_current_ma:
            self._set_current(self.normal_current_ma)     # llegó: sostiene sin recalentar el motor
        if not pushing or abs(velocity) > STALL_VELOCITY:
            self._stall_since = None
            return
        if self._stall_since is None:
            self._stall_since = now
            return
        waited = now - self._stall_since
        if self._current_now < self.current_limit_ma:
            if waited >= self.escalate_seconds:
                self._set_current(min(self._current_now + self.current_step_ma, self.current_limit_ma))
                self._stall_since = now
        elif waited >= self.stall_seconds:
            self._write_goal(present - self._turn)
            self.stalled = True
            self._stall_since = None
            print(f"[Pruner] stalled at {self._state:.2f} even at {self.current_limit_ma} mA: "
                  "not pushing until a new command")
