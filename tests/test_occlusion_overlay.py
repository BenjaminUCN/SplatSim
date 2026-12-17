"""Medidor del panel de cuánto tapa una hoja al tomate real, y su paso por la pregunta al operador."""
import unittest

import numpy as np


def scene(cover: float = 0.0) -> np.ndarray:
    """Hojas verdes con un tomate rojo de radio 25 px en (320, 180); cover = fracción del diámetro tapada
    desde la izquierda por una hoja."""
    import cv2
    img = np.full((360, 640, 3), (40, 120, 40), np.uint8)
    cv2.circle(img, (320, 180), 25, (200, 30, 20), -1)
    if cover:
        cv2.rectangle(img, (0, 0), (int(295 + 50 * cover), 359), (50, 110, 40), -1)
    return img


class OcclusionMeterTest(unittest.TestCase):
    def test_measures_covered_area(self):
        from splatsim.robots.station.occlusion_overlay import OcclusionMeter, draw_occlusion
        m = OcclusionMeter()
        self.assertEqual(m.measure(scene(), (310, 175), 25.0, "b0")["occluded_pct"], 0.0)
        # media anchura tapada = mitad del área; un cuarto de anchura = ~19.5 % del área
        self.assertAlmostEqual(m.measure(scene(0.5), (310, 175), 25.0, "b0")["occluded_pct"], 50, delta=5)
        self.assertAlmostEqual(m.measure(scene(0.25), (310, 175), 25.0, "b0")["occluded_pct"], 19.5, delta=5)
        out = draw_occlusion(scene(0.5), m.last, 50, 10)
        self.assertEqual(out.shape, (360, 640, 3))

    def test_reference_kept_per_key_and_reset(self):
        from splatsim.robots.station.occlusion_overlay import OcclusionMeter
        m = OcclusionMeter()
        m.measure(scene(), (320, 180), 25.0, "b0")
        # el modelo siguiente del bloque abre otra pregunta con la hoja ya puesta: misma referencia
        self.assertGreater(m.measure(scene(0.5), (320, 180), 25.0, "b0")["occluded_pct"], 40)
        # otra key sin referencia: lo que se ve pasa a ser el tomate entero
        self.assertEqual(m.measure(scene(0.5), (320, 180), 25.0, "b1")["occluded_pct"], 0.0)
        m.reset("b0")
        self.assertEqual(m.measure(scene(0.5), (320, 180), 25.0, "b0")["occluded_pct"], 0.0)

    def test_no_tomato(self):
        from splatsim.robots.station.occlusion_overlay import OcclusionMeter, draw_occlusion
        img = np.full((360, 640, 3), (40, 120, 40), np.uint8)
        m = OcclusionMeter()
        self.assertIsNone(m.measure(img, (320, 180), 25.0, "b0"))
        self.assertEqual(draw_occlusion(img, None, 50, 10).shape, img.shape)


class OperatorLeafCoverTest(unittest.TestCase):
    def test_prompt_carries_leaf_cover_and_measurement(self):
        from splatsim.robots.station.operator import OperatorMixin, OperatorPrompt

        class Server(OperatorMixin):
            operator = OperatorPrompt()

        s = Server()
        pid = s.operator_prompt("put the leaf", ["Start"], target=(0, 0, 0),
                                leaf_cover={"camera": "base_left_rgb", "target": 50, "key": "3"})
        self.assertEqual(s.operator.leaf_cover["camera"], "base_left_rgb")
        s.operator.leaf_cover_measured = {"occluded_pct": 47.0}
        s.operator.reply(pid, "Start")
        self.assertIsNone(s.operator.leaf_cover)
        self.assertEqual(s.operator_leaf_cover()["occluded_pct"], 47.0)
        s.operator_prompt("next", ["Ok"])
        self.assertIsNone(s.operator_leaf_cover())


if __name__ == "__main__":
    unittest.main()


def test_preview_mosaic_fits_three_views_in_two_columns():
    import numpy as np
    from splatsim.robots.station.panel import preview_mosaic
    views = [(n, np.full((360, 640, 3), v, np.uint8)) for n, v in (("a", 50), ("b", 100), ("c", 150))]
    out = preview_mosaic(views)
    assert out.shape == (720, 1280, 3)
    assert out[400, 320 + 100, 0] == 150 and out[400, 50, 0] == 0   # la tercera centrada abajo
    assert preview_mosaic(views[:1]).shape == (360, 640, 3)
