"""Pestaña Trials del panel (StationPanel): ensayos con run_policy_trials.py sobre una grilla del tomate.

Uno o varios modelos (varios -> --models, en orden rotado por bloque), grilla, posiciones, ensayos por
posición, condición, hoja delante del tomate (robot real), retomar una corrida (--resume), un ensayo en
la posición actual (--here), las preguntas al operador y el avance. Las opciones de inferencia son las
de Run → Policy → Inference (las comparte con Run). Valores iniciales: trial_options del servidor
(configs/xarm5_real.yaml en el real).
"""
import csv
import os
import re

from splatsim.utils.scene.apple_grid import APPLE_GRID_PATH, EVAL_GRID_PATH, load_grid

TRIALS_SCRIPT = "scripts/xarm5/trials/run_policy_trials.py"
TRIALS_OUTPUT = "~/data/policy_trials"      # output_dir por defecto de run_policy_trials.py
TRIAL_GRIDS = (EVAL_GRID_PATH, APPLE_GRID_PATH, "configs/eval_grid_6x3.yaml")
NEW_RUN = "new run"
NO_LEAF = "none"


def folder_name(name: str) -> str:
    """Como run_policy_trials.py nombra la carpeta de un modelo."""
    return re.sub(r"[^\w.+-]+", "_", name).strip("_")


def resumable_stamps(output_dir: str, folders: list[str]) -> list[str]:
    """Corridas (fecha de la carpeta) que todos los modelos tienen con trials.csv, recientes primero."""
    root = os.path.expanduser(output_dir)
    common = None
    for folder in folders:
        path = os.path.join(root, folder)
        stamps = {d for d in (os.listdir(path) if os.path.isdir(path) else [])
                  if os.path.isfile(os.path.join(path, d, "trials.csv"))}
        common = stamps if common is None else common & stamps
    return sorted(common or (), reverse=True)


def csv_rows(path: str) -> int:
    with open(path) as f:
        return max(sum(1 for line in f if line.strip()) - 1, 0)


def run_index(csv_path: str, n_models: int) -> int | None:
    """Lugar del modelo en la lista --models de la corrida: la columna model_index, o (corridas sin ella, de
    antes de las condiciones de hoja) deducido de su rotación: en el bloque b el orden empieza en el modelo
    b % n, así que model_order m es el modelo (b + m - 1) % n."""
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if (row.get("model_index") or "").strip().isdigit():
                return int(row["model_index"])
            try:
                return (int(row["block"]) + int(row["model_order"]) - 1) % n_models
            except (KeyError, TypeError, ValueError):
                continue
    return None


def original_order(items: list, csv_paths: list[str]) -> list:
    """items en el orden de --models de la corrida que se retoma (así la rotación sigue igual);
    si algún trials.csv no lo dice, sin cambios."""
    idx = [run_index(p, len(items)) for p in csv_paths]
    if None in idx or len(set(idx)) != len(idx):
        return items
    return [item for _, item in sorted(zip(idx, items))]


class TrialsTabMixin:
    """Necesita de StationPanel: v, s, _models, LOCAL_SUFFIX vía _local_suffix, _start_client,
    _policy_proc, _policy_label, _stop_policy, _inference_args, _model_problem, _dataset_args,
    _trial_args, _on_click, _on_user."""

    def _build_trials_gui(self):
        opts = getattr(self.s, "trial_options", None) or {}
        self._trial_info = {}
        self._trial_model_boxes = {}
        self._trial_checked = None          # None: aún no se eligió nada (se marcan los locales)
        self.v.gui.add_markdown("*Runs `run_policy_trials.py`. With several models, each position and "
                                "trial runs them all with the tomato in the same place, in rotating "
                                "order; each model writes its own folder in `~/data/policy_trials`.*")
        self._trial_models_folder = self.v.gui.add_folder("Models")
        with self.v.gui.add_folder("Grid"):
            grids = list(TRIAL_GRIDS)
            grid = str(opts.get("grid") or (EVAL_GRID_PATH if getattr(self.s, "camera_intrinsics", None)
                                            else APPLE_GRID_PATH))
            if grid not in grids:
                grids.insert(0, grid)
            self._trial_grid = self.v.gui.add_dropdown("Grid", grids, initial_value=grid,
                                                       hint="--grid_path")
            self._trial_positions = self.v.gui.add_text(
                "Positions", str(opts.get("positions") or ""),
                hint="Grid indices, e.g. 4-15 or 0,2,5-7 (empty = all)")
            self._trials_per_pos = self.v.gui.add_number(
                "Trials per position", int(opts.get("trials_per_position") or 3), min=1, step=1)
            self._trial_seconds = self.v.gui.add_number(
                "Trial seconds", float(opts.get("trial_seconds") or 15.0), min=1.0, step=1.0)
            self._trial_grid_info = self.v.gui.add_markdown("")
        with self.v.gui.add_folder("Condition"):
            self._trial_condition = self.v.gui.add_text(
                "Condition", str(opts.get("condition") or ""),
                hint="Free label saved in trials.csv (condition column), e.g. baseline, wind, lamp_left, "
                     "occl_base_left")
        with self.v.gui.add_folder("Leaf occlusion"):
            self.v.gui.add_markdown("*Real robot. Ticked conditions all run with the tomato in the same place "
                                    "(`--leaf_conditions`): a leaf covering the tomato in that camera while the "
                                    "others stay clear. Each camera runs only the models that use it.*")
            self._trial_leaf_conds = {NO_LEAF: self.v.gui.add_checkbox(
                "No leaf", True, hint="Baseline in the same rounds: the leaf out of every view")}
            for cam in getattr(self.s, "camera_names", []):
                self._trial_leaf_conds[cam] = self.v.gui.add_checkbox(
                    f"Leaf on {cam}", False,
                    hint=f"The leaf covers the tomato in {cam}; the panel shows the cover in every view")
            self._trial_leaf_all = self.v.gui.add_checkbox(
                "All models in every condition", False,
                hint="--leaf_all_models: also run the models that do not use the covered camera")
            self._trial_leaf_pct = self.v.gui.add_number("Leaf covers %", 50.0, min=0.0, max=100.0, step=5.0,
                                                         hint="--leaf_cover_pct")
            self._trial_leaf_tol = self.v.gui.add_number("Tolerance ± %", 10.0, min=1.0, max=50.0, step=1.0,
                                                         hint="--leaf_cover_tol")
        with self.v.gui.add_folder("Resume"):
            self._trial_resume = self.v.gui.add_dropdown(
                "Run", [NEW_RUN], hint="--resume: continue a stopped run of the checked models in its own "
                                       "folders, skipping the trials already in its trials.csv. Use the same "
                                       "grid, positions, trials per position and leaf conditions")
            refresh = self.v.gui.add_button("Refresh runs")
            self._trial_resume_info = self.v.gui.add_markdown("")
        self._trial_inference = self.v.gui.add_markdown("")
        run = self.v.gui.add_button("Run Trials", color="blue")
        here = self.v.gui.add_button(
            "Record one trial here",
            hint="One trial of the checked model with the tomato where it is now (not moved): recording "
                 "starts when the policy starts acting and lasts Trial seconds")
        stop = self.v.gui.add_button("Stop")
        self._trial_progress = self.v.gui.add_progress_bar(0.0, visible=False)
        self._trial_status = self.v.gui.add_markdown("")
        # preguntas de run_policy_trials.py al operador (en el real: poner el tomate, resultado)
        self._op_folder = self.v.gui.add_folder("Operator", visible=False)
        with self._op_folder:
            self._op_text = self.v.gui.add_markdown("")
        self._op_buttons = None
        self._op_shown = None

        self._on_user(self._trial_grid, lambda _: self._show_trial_grid())
        self._on_user(self._trial_positions, lambda _: self._show_trial_grid())
        self._on_user(self._trials_per_pos, lambda _: self._show_trial_grid())
        self._on_user(self._trial_resume, lambda _: self._show_resume_info())
        for box in (*self._trial_leaf_conds.values(), self._trial_leaf_all):
            self._on_user(box, lambda _: self._show_trial_grid())
        self._on_click(refresh, self._refresh_resume)
        self._on_click(run, self._run_trials)
        self._on_click(here, self._record_trial_here)
        self._on_click(stop, self._stop_policy)
        self._refresh_trial_models()
        self._show_trial_inference()

    # ── modelos ──────────────────────────────────────────────────────────────
    def _refresh_trial_models(self):
        """Una casilla por modelo del registro (rehecha con Reload Registry); al principio se marcan
        los cargados a mano (configs/local_models.yaml, los del robot real)."""
        if not hasattr(self, "_trial_model_boxes"):
            return                       # _load_models corre antes de construir la pestaña
        if self._trial_model_boxes:
            self._trial_checked = [label for label, box in self._trial_model_boxes.items() if box.value]
        for box in self._trial_model_boxes.values():
            box.remove()
        self._trial_model_boxes = {}
        with self._trial_models_folder:
            for label, (_, model) in self._models.items():
                checked = (label.endswith(self._local_suffix) if self._trial_checked is None
                           else label in self._trial_checked)
                box = self.v.gui.add_checkbox(label, checked,
                                              hint=f"cameras: {', '.join(model.get('cameras', []))}")
                self._on_user(box, lambda _: self._on_trial_models_changed())
                self._trial_model_boxes[label] = box
        self._on_trial_models_changed()

    def _trial_models(self) -> list:
        """[(etiqueta, modelo)] marcados, en el orden de la lista."""
        return [(label, self._models[label][1]) for label, box in self._trial_model_boxes.items()
                if box.value and label in self._models]

    def _on_trial_models_changed(self):
        self._refresh_resume()
        self._show_trial_grid()

    def _run_folders(self, models) -> list[str]:
        """Carpeta de cada modelo en output_dir, como la elige run_policy_trials.py."""
        if len(models) == 1:
            return [folder_name(models[0][0].removesuffix(self._local_suffix))]
        return [folder_name(os.path.basename(m["path"].rstrip("/"))) for _, m in models]

    # ── grilla y retomar ─────────────────────────────────────────────────────
    def _trial_plan(self):
        """(grilla, posiciones o None, total de ensayos) o un texto con el problema."""
        from splatsim.robots.station.panel import parse_indices
        grid = load_grid(self._trial_grid.value)
        if not grid:
            return f"`{self._trial_grid.value}` has no positions"
        try:
            positions = parse_indices(self._trial_positions.value, len(grid))
        except ValueError as e:
            return f"Positions: {e}"
        n_pos = len(positions if positions is not None else grid)
        models = self._trial_models()
        per_round = sum(len(self._condition_models(models, c)) for c in self._leaf_conditions()) \
            if self._leaf_conditions() else len(models)
        total = n_pos * int(self._trials_per_pos.value) * max(per_round, 1)
        return grid, positions, total

    def _leaf_conditions(self) -> list:
        """Condiciones marcadas ("none" y cámaras); [] si no hay ninguna cámara (sin hojas)."""
        conds = [c for c, box in self._trial_leaf_conds.items() if box.value]
        return conds if any(c != NO_LEAF for c in conds) else []

    def _condition_models(self, models, cond) -> list:
        if cond == NO_LEAF or self._trial_leaf_all.value:
            return models
        return [(label, m) for label, m in models if cond in m.get("cameras", [])]

    def _show_trial_grid(self):
        plan = self._trial_plan()
        if isinstance(plan, str):
            self._trial_grid_info.content = f"**⚠ {plan}**"
            return
        grid, positions, total = plan
        models = self._trial_models()
        conds = self._leaf_conditions()
        minutes = total * (float(self._trial_seconds.value) + (60 if conds else 45)) / 60   # reset, respuesta, hoja
        per = (" + ".join(f"{len(self._condition_models(models, c))} {'no leaf' if c == NO_LEAF else c}"
                          for c in conds) if conds else f"{len(models)} model{'s' if len(models) != 1 else ''}")
        lines = [f"{len(positions) if positions is not None else len(grid)} of {len(grid)} positions × "
                 f"{int(self._trials_per_pos.value)} × ({per}) = **{total} trials** (~{minutes / 60:.1f} h)"]
        empty = [c for c in conds if c != NO_LEAF and not self._condition_models(models, c)]
        if empty:
            lines.append(f"**⚠ no ticked model uses {', '.join(empty)}**")
        self._trial_grid_info.content = "  \n".join(lines)

    def _refresh_resume(self):
        models = self._trial_models()
        stamps = resumable_stamps(TRIALS_OUTPUT, self._run_folders(models)) if models else []
        current = self._trial_resume.value
        self._trial_resume.options = [NEW_RUN, *stamps]
        self._trial_resume.value = current if current in stamps else NEW_RUN
        self._show_resume_info()

    def _show_resume_info(self):
        stamp = self._trial_resume.value
        if stamp == NEW_RUN:
            self._trial_resume_info.content = ""
            return
        root = os.path.expanduser(TRIALS_OUTPUT)
        done = [f"{folder}: {csv_rows(os.path.join(root, folder, stamp, 'trials.csv'))}"
                for folder in self._run_folders(self._trial_models())]
        self._trial_resume_info.content = "trials done — " + ", ".join(done)

    def _show_trial_inference(self):
        args = " ".join(self._inference_args())
        self._trial_inference.content = (f"Inference (Run → Policy → Inference): `{args}`" if args
                                         else "Inference: model defaults (Run → Policy → Inference)")

    # ── correr ───────────────────────────────────────────────────────────────
    def _trial_problem(self, models) -> str | None:
        if self._policy_proc is not None:
            return f"{self._policy_label} is running: press Stop first"
        if not models:
            return "check at least one model"
        for label, model in models:
            problem = self._model_problem(model)
            if problem:
                return f"{label}: {problem}"
        empty = [c for c in self._leaf_conditions() if c != NO_LEAF and not self._condition_models(models, c)]
        if empty:
            return f"no ticked model uses {', '.join(empty)} (or tick All models in every condition)"
        return None

    def _condition_args(self) -> list:
        args = []
        if self._trial_condition.value.strip():
            args += ["--condition", self._trial_condition.value.strip()]
        conds = self._leaf_conditions()
        if conds:
            args += ["--leaf_conditions", *conds,
                     "--leaf_cover_pct", f"{float(self._trial_leaf_pct.value):g}",
                     "--leaf_cover_tol", f"{float(self._trial_leaf_tol.value):g}"]
            if self._trial_leaf_all.value:
                args.append("--leaf_all_models")
        return args

    def _model_args(self, models) -> list:
        """Un modelo: --checkpoint y su carpeta con el nombre del registro (como antes); varios: --models."""
        if len(models) == 1:
            label, model = models[0]
            return ["--checkpoint", model["path"], *self._dataset_args(model), *self._trial_args(model),
                    "--run_name", label.removesuffix(self._local_suffix)]
        return ["--models", *[m["path"] for _, m in models]]

    def _run_trials(self):
        self._show_trial_inference()
        models = self._trial_models()
        problem = self._trial_problem(models)
        plan = problem or self._trial_plan()
        if isinstance(plan, str):
            self._trial_status.content = f"**Cannot run**: {plan}"
            return
        _, positions, total = plan
        extra = ["--grid_path", self._trial_grid.value,
                 "--trials_per_position", str(int(self._trials_per_pos.value)), *self._condition_args()]
        if positions is not None:
            extra += ["--positions", *map(str, positions)]
        if self._trial_resume.value != NEW_RUN:
            extra += ["--resume", self._trial_resume.value]
            root = os.path.expanduser(TRIALS_OUTPUT)
            models = original_order(models, [os.path.join(root, folder, self._trial_resume.value, "trials.csv")
                                             for folder in self._run_folders(models)])
        label = models[0][0] if len(models) == 1 else f"{len(models)} models"
        self._start_trials(label, self._model_args(models), extra, total)

    def _record_trial_here(self):
        self._show_trial_inference()
        models = self._trial_models()
        problem = self._trial_problem(models)
        if problem is None and len(models) != 1:
            problem = "check exactly one model"
        if problem:
            self._trial_status.content = f"**Cannot run**: {problem}"
            return
        self._start_trials(models[0][0], self._model_args(models),
                           ["--here", "--trials_per_position", "1", *self._condition_args()], 1)

    def _start_trials(self, label, model_args: list, extra: list, n: int):
        cmd = [TRIALS_SCRIPT, *model_args, *self._inference_args(),
               "--robot_port", str(self.s.zmq_port),
               "--trial_seconds", str(float(self._trial_seconds.value)), *extra]
        self._trial_info = {"done": 0, "total": n, "last": "", "root": None, "loading": "loading the model..."}
        self._trial_progress.value, self._trial_progress.visible = 0.0, True
        self._trial_status.content = f"0/{n} trials — loading the model..."
        self._start_client(cmd, label, trials=True)

    def _show_trials_progress(self):
        info = self._trial_info
        done, total = info["done"], info["total"]
        self._trial_progress.value = 100.0 * done / max(total, 1)
        lines = [f"{done}/{total} trials" + (f" — now {info['last']}" if info["last"] and done < total else
                                              f" — {info['loading']}" if info.get("loading") else "")]
        if info.get("result"):
            lines.append(info["result"])
        for root in info.get("roots") or ([info["root"]] if info.get("root") else []):
            lines.append(f"results in `{root}`")
        if info.get("end"):
            lines.append(info["end"])
        self._trial_status.content = "  \n".join(lines)
