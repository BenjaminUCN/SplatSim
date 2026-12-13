"""Lamina los soportes de etiquetas para la A1 mini con hardware/orbit_rig/slice_bambu.py (de costado, sin soportes)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "orbit_rig"))
import slice_bambu as sb  # noqa: E402
sb.PLATES = {"soportes_h120_x2": (["soporte_h120", "soporte_h120"], sb.FAST),
             "soporte_h120_x1": (["soporte_h120"], sb.FAST)}
sys.argv = [sys.argv[0], *sys.argv[1:], "--stl", str(Path.home() / "data/cad/tag_stands")]
sb.main()
