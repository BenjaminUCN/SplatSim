"""Lamina la tapa B3 con la caja de la OpenRB-150 para la A1 mini (PLA genérico)."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "orbit_rig"))
import slice_bambu as sb
sb.FILAMENT = "Generic PLA @BBL A1M"
sb.PLATES = {"1_tapa_openrb": (["tapa_B3_openrb", "tapita_openrb"], {**sb.FAST, "wall_loops": "3", "layer_height": "0.2"})}
sys.argv = [sys.argv[0], *sys.argv[1:], "--stl", str(__import__("pathlib").Path.home() / "data/cad/pruner_openrb")]
sb.main()
