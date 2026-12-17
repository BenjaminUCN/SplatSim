"""Preguntas al operador: un cliente (run_policy_trials.py) las hace por ZMQ y el panel las muestra
con un botón por opción. En el robot real así se pide poner el tomate antes de cada ensayo y
marcar el resultado al final (no hay posición del tomate para medirlo)."""
import threading


class OperatorPrompt:
    def __init__(self):
        self._lock = threading.Lock()
        self.id = 0                  # cambia con cada pregunta: el panel la redibuja
        self.text: str | None = None
        self.options: list[str] = []
        self._answer: str | None = None
        # posición del tomate pedida (el panel la dibuja sobre wrist_rgb): índice en grid y la grilla
        self.target_index: int | None = None
        self.target: tuple | None = None
        self.grid: list | None = None
        # hoja delante del tomate (run_policy_trials.py --leaf_conditions): {camera, target, tolerance, key}
        # (camera None: sin hoja); el panel mide cuánto tapa en cada cámara y deja en leaf_cover_measured
        # {cámara: última medición o None}
        self.leaf_cover: dict | None = None
        self.leaf_cover_measured: dict | None = None

    def ask(self, text: str | None, options: list[str], target_index: int | None = None,
            target=None, grid=None, leaf_cover: dict | None = None) -> int:
        """Muestra una pregunta (text None la quita); devuelve su id para leer la respuesta.
        target_index/target/grid: dónde poner el tomate (el panel lo proyecta en wrist_rgb)."""
        with self._lock:
            self.id += 1
            self.text, self.options, self._answer = text, list(options), None
            self.target_index = None if target_index is None else int(target_index)
            self.target = None if target is None else tuple(float(v) for v in target)
            self.grid = None if grid is None else [tuple(float(v) for v in p) for p in grid]
            self.leaf_cover = None if leaf_cover is None else dict(leaf_cover)
            self.leaf_cover_measured = None
            return self.id

    def reply(self, prompt_id: int, option: str) -> None:
        with self._lock:
            if prompt_id == self.id and self.text is not None:
                self._answer, self.text, self.options = option, None, []
                self.target_index = self.target = self.grid = self.leaf_cover = None

    def poll(self, prompt_id: int) -> str | None:
        with self._lock:
            return self._answer if prompt_id == self.id else None


class OperatorMixin:
    """REMOTE_METHODS operator_prompt / operator_answer para un servidor con self.operator."""

    def operator_prompt(self, text: str | None = None, options=(), target_index=None, target=None,
                        grid=None, leaf_cover=None) -> int:
        return self.operator.ask(text, list(options), target_index, target, grid, leaf_cover)

    def operator_answer(self, prompt_id: int) -> str | None:
        return self.operator.poll(prompt_id)

    def operator_leaf_cover(self) -> dict | None:
        """La última medición del panel de cuánto tapa la hoja (la de la pregunta abierta o la recién
        respondida), por cámara: {cámara: {occluded_pct, visible_px, reference_px, u, v, r_px} o None}."""
        return self.operator.leaf_cover_measured
