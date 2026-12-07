"""Qué RealSense va con cada nombre de cámara (configs/xarm5_real.yaml), desde el panel del robot real.

  list_realsense()        las conectadas: serial, modelo, USB (3.2 / 2.1) y puerto físico (p. ej. 4-1.3).
                          Corre en un subproceso: librealsense no queda cargado en el servidor.
  read_assignments(path)  nombre -> {serial, port (ZMQ), flip}
  save_assignments(path, {nombre: {"serial": ..., "flip": ...}})
                          reescribe solo esos campos en el texto del yaml (los comentarios quedan) y
                          comprueba que el archivo vuelve a leerse con lo pedido.
  restart_nodes(path)     detiene scripts/launch_camera_nodes.py (los de una terminal también) y lo
                          vuelve a lanzar con --config path; los clientes ZMQ del servidor se reconectan.

Las cámaras se asignan por serial, así que cambiarlas de puerto USB no cambia qué nombre es cuál; el puerto
físico y el USB se muestran para ver que todas siguen en USB 3 después de mover cables.
"""
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
NODES_SCRIPT = "scripts/launch_camera_nodes.py"
NODES_LOG = Path("~/.cache/splatsim/tools/camera_nodes.log").expanduser()

_LIST = r"""
import json, pyrealsense2 as rs
out = []
for d in rs.context().query_devices():
    g = lambda k: d.get_info(k) if d.supports(k) else ""
    out.append({"serial": g(rs.camera_info.serial_number), "model": g(rs.camera_info.name).replace("Intel RealSense ", ""),
                "usb": g(rs.camera_info.usb_type_descriptor), "path": g(rs.camera_info.physical_port)})
print(json.dumps(out))
"""


def _usb_port(path: str) -> str:
    """'.../usb4/4-1/4-1.3/4-1.3:1.0/video4linux/video10' -> '4-1.3' (bus-puerto[.puerto del hub])."""
    ports = re.findall(r"/(\d+-[\d.]+)(?=/|:)", path)
    return ports[-1] if ports else "?"


def list_realsense(timeout: float = 10.0) -> list[dict]:
    r = subprocess.run([sys.executable, "-c", _LIST], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError((r.stderr.strip().splitlines() or ["pyrealsense2 failed"])[-1])
    devices = json.loads(r.stdout.strip().splitlines()[-1])
    for d in devices:
        d["port"] = _usb_port(d.pop("path"))
    return sorted(devices, key=lambda d: d["port"])


def read_assignments(path: str) -> dict:
    with open(path) as f:
        cams = (yaml.safe_load(f) or {}).get("cameras") or {}
    return {name: {"serial": None if c.get("serial") is None else str(c["serial"]),
                   "port": c.get("port"), "flip": bool(c.get("flip", False))}
            for name, c in cams.items()}


def _entry_span(text: str, name: str) -> tuple[int, int]:
    """Inicio y fin (después de la '}') de la entrada `  name: {...}` activa (no comentada)."""
    m = re.search(rf"^(\s+){re.escape(name)}:\s*{{", text, re.M)
    if m is None:
        raise ValueError(f"{name}: no está como entrada {{...}} en el yaml")
    depth, i = 0, m.end() - 1
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return m.start(), i + 1
        i += 1
    raise ValueError(f"{name}: falta la '}}' de su entrada")


def _set_field(entry: str, key: str, value: str, after: str) -> str:
    pat = rf"(\b{key}:\s*)(\"[^\"]*\"|'[^']*'|[^,}}\s]+)"
    if re.search(pat, entry):
        return re.sub(pat, lambda m: m.group(1) + value, entry, count=1)
    m = re.search(rf"\b{after}:\s*[^,}}]+", entry)
    if m is None:
        raise ValueError(f"no encuentro {after} para poner {key}")
    return entry[:m.end()] + f", {key}: {value}" + entry[m.end():]


def save_assignments(path: str, changes: dict) -> list[str]:
    """changes: nombre -> {"serial": str | None, "flip": bool}. Devuelve las líneas de lo que cambió."""
    text = Path(path).read_text()
    before = read_assignments(path)
    done = []
    for name, ch in changes.items():
        if name not in before:
            raise ValueError(f"{name} no está en cameras de {path}")
        start, end = _entry_span(text, name)
        entry = text[start:end]
        serial = ch.get("serial")
        if serial != before[name]["serial"]:
            entry = _set_field(entry, "serial", "null" if serial is None else f'"{serial}"', "port")
            done.append(f"{name}: serial {before[name]['serial']} -> {serial}")
        if bool(ch.get("flip")) != before[name]["flip"]:
            entry = _set_field(entry, "flip", "true" if ch.get("flip") else "false", "port")
            done.append(f"{name}: flip {before[name]['flip']} -> {bool(ch.get('flip'))}")
        text = text[:start] + entry + text[end:]
    if not done:
        return []
    serials = [c.get("serial") for c in changes.values() if c.get("serial")]
    if len(serials) != len(set(serials)):
        raise ValueError("the same camera is assigned to two names")
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text)
    after = read_assignments(str(tmp))
    for name, ch in changes.items():
        if after[name]["serial"] != ch.get("serial") or after[name]["flip"] != bool(ch.get("flip")):
            tmp.unlink()
            raise ValueError(f"{name}: the rewritten yaml does not read back as requested")
    os.replace(tmp, path)
    return done


def node_pids() -> list[int]:
    """Procesos python cuyo script es launch_camera_nodes.py (el principal y sus hijos por cámara); no
    una shell que solo lo nombre en su línea de comandos."""
    pids = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            argv = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if (len(argv) > 1 and b"python" in Path(argv[0].decode(errors="ignore")).name.encode()
                and argv[1].decode(errors="ignore").endswith("launch_camera_nodes.py")):
            pids.append(int(d.name))
    return pids


def restart_nodes(config_path: str, wait: float = 5.0) -> str:
    """Detiene los camera nodes que haya y los lanza de nuevo (log en NODES_LOG)."""
    pids = node_pids()
    for p in pids:
        try:
            os.kill(p, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + wait
    while node_pids() and time.monotonic() < deadline:
        time.sleep(0.2)
    for p in node_pids():
        os.kill(p, signal.SIGKILL)
    time.sleep(1.0)                       # que librealsense suelte los dispositivos
    NODES_LOG.parent.mkdir(parents=True, exist_ok=True)
    log = open(NODES_LOG, "w")
    subprocess.Popen([sys.executable, NODES_SCRIPT, "--config", str(config_path)], cwd=REPO_ROOT,
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    return f"stopped {len(pids)} process(es), started {NODES_SCRIPT} (log {NODES_LOG})"


def log_tail(n: int = 6) -> str:
    try:
        lines = [ln for ln in NODES_LOG.read_text().splitlines() if "Warning" not in ln]
    except FileNotFoundError:
        return ""
    return "\n".join(lines[-n:])
