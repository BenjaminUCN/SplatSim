"""Lamina los soportes de las cámaras base para la A1 mini con hardware/orbit_rig/slice_bambu.py (3 placas)."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "orbit_rig"))
import slice_bambu as sb
# brim de 5 mm por fuera: las placas son delgadas (3.5 y 5 mm) y largas, y se levantaban en las esquinas (26-nov)
BRIM = {"brim_type": "outer_only", "brim_width": "5"}
sb.PLATES = {
    "1_placa_base_left": (["placa_base_left"], {**sb.FAST, **BRIM}),
    "2_placa_base_right": (["placa_base_right"], {**sb.FAST, **BRIM}),
    "3_postes": (["poste_left", "poste_right"], {**sb.FAST, **BRIM, "wall_loops": "3"}),
}
sys.argv = [sys.argv[0], *sys.argv[1:], "--stl", str(__import__("pathlib").Path.home() / "data/cad/base_camera_mount")]
sb.main()
