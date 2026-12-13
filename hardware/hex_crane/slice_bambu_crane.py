"""Lamina la grúa hexagonal para la A1 mini con hardware/orbit_rig/slice_bambu.py (una placa)."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "orbit_rig"))
import slice_bambu as sb
# flujo máximo del PLA genérico: 12 mm³/s, así que el tiempo depende sobre todo del material
sb.FILAMENT = "Generic PLA @BBL A1M"
FAST_STRONG = {"wall_loops": "3", "sparse_infill_density": "15%", "top_shell_layers": "3", "bottom_shell_layers": "3",
               "brim_type": "outer_only", "brim_width": "3"}
sb.PLATES = {"2_grua_rapida": (["union_tripode", "porta_varilla"], FAST_STRONG)}
sys.argv = [sys.argv[0], *sys.argv[1:], "--stl", str(__import__("pathlib").Path.home() / "data/cad/hex_crane")]
sb.main()
