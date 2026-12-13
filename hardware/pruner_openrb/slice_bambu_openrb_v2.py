"""Lamina las piezas v2 del pruner con la OpenRB-150 para la A1 mini (PLA genérico)."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "orbit_rig"))
import slice_bambu as sb
sb.FILAMENT = "Generic PLA @BBL A1M"
STRONG = {**sb.FAST, "wall_loops": "3", "top_shell_layers": "4", "bottom_shell_layers": "3", "sparse_infill_density": "20%"}
# Borde de 5 mm forzado: con el auto_brim de Bambu la bandeja salió con una esquina levantada (4-dic).
BRIM = {"brim_type": "outer_only", "brim_width": "5"}
SMALL = {**sb.FAST, **BRIM, "wall_loops": "3", "layer_height": "0.2"}
sb.PLATES = {"1_base_v7": (["base_v7"], STRONG), "2_disco_4t": (["disco_4t"], STRONG),
             "3_bandeja": (["bandeja"], SMALL), "4_tapita": (["tapita"], SMALL)}
sys.argv = [sys.argv[0], *sys.argv[1:], "--stl", str(__import__("pathlib").Path.home() / "data/cad/pruner_openrb/v2")]
sb.main()
