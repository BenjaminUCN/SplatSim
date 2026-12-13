"""Catálogo legible de los modelos entrenados, generado desde configs/registry.yaml.

    python scripts/xarm5/dataset/models_catalog.py                    # escribe docs/experiments/catalogo_modelos.md
    python scripts/xarm5/dataset/models_catalog.py --fill-registry    # además pone name/description en el registro
    bash scripts/xarm5/dataset/update_models.sh                       # regenera el registro y luego el catálogo

Agrupa por etapa y por familia (las semillas de un mismo modelo van en una fila) según
configs/model_families.yaml, donde están el nombre formal y la descripción de cada familia. Las columnas técnicas
(cámaras, dataset, H/A, pasos, opciones) salen del train_config de cada modelo en el registro. Un modelo sin
familia aparece en «Sin clasificar» con la descripción de docs/experiments/modelos.md (la escriben las colas) o
del registro.

--fill-registry escribe el nombre formal y la descripción de la familia en los campos manuales `name` y
`description` del registro cuando están vacíos; build_registry.py los conserva al regenerar.
"""
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import tyro
import yaml

REPO = Path(__file__).resolve().parents[3]
SEED = re.compile(r"_s(\d+)(?=_\d+k_|$)")
FLAG_NAMES = {   # train_config -> abreviatura en la columna de opciones
    "color_augmentation": "color", "relative_actions": "deltas", "sharpness_augmentation": "nitidez",
}


@dataclass
class Args:
    registry: str = "configs/registry.yaml"
    families: str = "configs/model_families.yaml"
    queue_log: str = "docs/experiments/modelos.md"
    out: str = "docs/experiments/catalogo_modelos.md"
    fill_registry: bool = False


def family_of(model: str, stages: list) -> tuple[int, str, str] | None:
    """(índice de etapa, nombre formal, descripción) de la primera familia que calza."""
    for i, stage in enumerate(stages):
        for fam in stage["families"]:
            if m := re.search(fam["match"], model):
                return i, fam["name"].format(*([None] + list(m.groups()))), fam["description"]
    return None


def model_date(model: str, entry: dict) -> datetime | None:
    for key in ("started", "saved"):
        if entry.get(key):
            return datetime.strptime(entry[key], "%Y-%m-%d %H:%M")
    if m := re.search(r"_(\d{2})(\d{2})(?:_\d{4})?$", model):
        try:
            return datetime(2026, int(m.group(1)), int(m.group(2)))
        except ValueError:
            return None
    return None


def cameras(entry: dict) -> str:
    tc = entry.get("train_config") or {}
    cams = entry.get("cameras") or tc.get("cameras") or []
    short = [c.replace("_rgb", "").replace("base_", "") for c in cams]
    return " + ".join(short) if short else (tc.get("arrangement") or "?")


def options(entry: dict) -> str:
    tc = entry.get("train_config") or {}
    out = []
    if tc.get("objective") == "flow":
        out.append("flujo")
    out += [abbr for key, abbr in FLAG_NAMES.items() if tc.get(key)]
    if tc.get("camera_dropout"):
        cams = ",".join(c.replace("_rgb", "") for c in tc["camera_dropout"])
        out.append(f"dropout {cams} p{tc.get('camera_dropout_p')}")
    if tc.get("mirror_cameras"):
        out.append("espejo base")
    if tc.get("image_augmentation") is False and tc.get("group_norm"):
        out.append("sin recorte")
    return ", ".join(out) or "—"


def dataset_short(entry: dict) -> str:
    ds = entry.get("dataset") or (entry.get("train_config") or {}).get("dataset_id", "").removeprefix("local/")
    ds = re.sub(r"^splatsim_xarm5_lite_", "", ds or "?")
    ep = re.search(r"-(\d+)ep-", entry.get("suggested_name") or "")
    return f"`{ds}`" + (f" ({ep.group(1)} ep)" if ep else "")


def arch(entry: dict) -> str:
    tc = entry.get("train_config") or {}
    steps = tc.get("training_steps")
    ha = f"{entry.get('horizon')}/{entry.get('n_action_steps')}"
    return f"{ha}, {steps // 1000}k" if steps else ha


def queue_descriptions(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            cols = [c.strip() for c in line.strip("|").split("|")]
            if len(cols) == 6 and cols[1] not in ("modelo", "---"):
                out[cols[1]] = cols[5]
    return out


def row(fam_name: str, desc: str, members: list) -> str:
    members.sort(key=lambda x: (x[2] or datetime.min, x[0]))
    seeds = sorted({s for _, _, _, s in members if s is not None})
    dates = sorted({d.date() for _, _, d, _ in members if d})
    date = "" if not dates else dates[0].strftime("%d-%m-%y") if len(dates) == 1 else \
        f"{dates[0]:%d-%m-%y} a {dates[-1]:%d-%m-%y}"
    e = members[0][1]
    folders = "<br>".join(f"`{m}`" for m, *_ in members) if len(members) <= 3 else \
        f"`{members[0][0]}` (+{len(members) - 1})"
    unfinished = [m for m, en, *_ in members if not en.get("finished")]
    if unfinished:
        desc += f" (sin terminar: {', '.join(unfinished)})"
    seed_txt = " ".join(f"s{s}" for s in seeds) if seeds else "—"
    return (f"| **{fam_name}** | {desc} | {seed_txt} | {date or '?'} | {cameras(e)} | {dataset_short(e)} | "
            f"{arch(e)} | {options(e)} | {folders} |")


def fill_registry(path: Path, names: dict) -> int:
    """Pone name/description de la familia en los campos vacíos del registro (edición de texto: conserva el formato)."""
    lines, n, current = path.read_text().splitlines(keepends=True), 0, None
    in_models = False
    for i, line in enumerate(lines):
        if line.startswith("models:"):
            in_models = True
        elif in_models and re.match(r"^  \S.*:$", line):
            current = line.strip().rstrip(":").split("/", 1)[-1]
        elif in_models and current in names and line in ("    name: ''\n", "    description: ''\n"):
            field = line.split(":")[0].strip()
            value = names[current][0 if field == "name" else 1]
            lines[i] = f"    {field}: {yaml.safe_dump(value, allow_unicode=True, width=10**6).strip().removesuffix('...').strip()}\n"
            n += 1
    path.write_text("".join(lines))
    return n


def main(args: Args) -> None:
    registry = yaml.safe_load((REPO / args.registry).read_text())
    cfg = yaml.safe_load((REPO / args.families).read_text())
    stages = cfg["stages"]
    queue_desc = queue_descriptions(REPO / args.queue_log)

    grouped = defaultdict(lambda: defaultdict(list))   # etapa -> familia -> miembros
    fam_desc, unmatched, names = {}, [], {}
    for key, entry in registry["models"].items():
        model = key.split("/", 1)[-1]
        seed = SEED.search(model)
        member = (model, entry, model_date(model, entry), int(seed.group(1)) if seed else None)
        if fam := family_of(model, stages):
            i, name, desc = fam
            grouped[i][name].append(member)
            fam_desc[name] = desc
            names[model] = (name, desc)
        else:
            unmatched.append(member)

    n_models = len(registry["models"])
    out = [
        "# Catálogo de modelos entrenados",
        "",
        f"Generado el {datetime.now():%Y-%m-%d %H:%M} desde `configs/registry.yaml` "
        f"(registro del {registry.get('generated', '?')}) con `scripts/xarm5/dataset/models_catalog.py`. "
        "No editar a mano: los nombres y descripciones están en `configs/model_families.yaml`; "
        "para actualizar, `bash scripts/xarm5/dataset/update_models.sh`.",
        "",
        f"{n_models} modelos en {sum(len(f) for f in grouped.values()) + len(unmatched)} familias. "
        "Cada fila junta las semillas de un mismo modelo (nunca se juntan modelos distintos). "
        "Las evaluaciones están en el resultados.md de cada etapa y, desde el 3-dic, en [modelos.md](modelos.md).",
        "",
        "## Nomenclatura",
        "",
        "| Término | Significado |",
        "|---|---|",
        *[f"| **{k}** | {v} |" for k, v in cfg["glossary"].items()],
        "| **H/A, pasos** | Horizonte de predicción / acciones ejecutadas por predicción, y pasos de entrenamiento |",
        "| **Opciones** | color: variación de color; deltas: acciones relativas al estado; nitidez: variación de nitidez; "
        "dropout: cámaras en negro al entrenar; espejo base: encoder base compartido en espejo; flujo: objetivo de flow matching |",
        "",
        "## Índice",
        "",
    ]
    index_at = len(out)
    header = ["| Modelo | Descripción | Semillas | Fecha | Cámaras | Dataset | H/A, pasos | Opciones | Carpetas |",
              "|---|---|---|---|---|---|---|---|---|"]
    body, index = [], []
    for i in sorted(grouped, reverse=True):      # lo más reciente arriba
        stage = stages[i]
        fams = grouped[i]
        anchor = re.sub(r"[^\w\- ]", "", stage["title"].lower()).replace(" ", "-")
        index.append(f"- [{stage['title']}](#{anchor}) — {', '.join(fams)}")
        body += ["", f"## {stage['title']}", ""]
        if stage.get("results"):
            body += [f"Resultados: [{stage['results']}]({stage['results']})", ""]
        body += header
        order = sorted(fams.items(), key=lambda kv: min((m[2] or datetime.min) for m in kv[1]))
        body += [row(name, fam_desc[name], members) for name, members in order]
    if unmatched:
        index.insert(0, "- [Sin clasificar](#sin-clasificar)")
        sin = ["", "## Sin clasificar", "",
               "Modelos sin familia en `configs/model_families.yaml` (agrégala ahí). Descripción de la cola o del registro.",
               "", *header]
        for m in sorted(unmatched, key=lambda x: x[2] or datetime.min, reverse=True):
            desc = queue_desc.get(m[0]) or m[1].get("description") or "—"
            sin.append(row(m[0], desc, [m]))
        body = sin + body
    out[index_at:index_at] = index
    (REPO / args.out).write_text("\n".join(out + body) + "\n")
    print(f"{args.out}: {n_models} modelos, {len(unmatched)} sin clasificar")
    if args.fill_registry:
        print(f"registro: {fill_registry(REPO / args.registry, names)} campos name/description completados")


if __name__ == "__main__":
    main(tyro.cli(Args))
