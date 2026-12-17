"""RealSense solo con color, para los camera nodes (scripts/launch_camera_nodes.py).

El servidor del robot real descarta la profundidad (XArm5RealServer._read_cameras) y pedirla hace que una
cámara cuyo sensor de profundidad se cuelga (la D415 de la muñeca, 16-dic) no entregue ni el color. Con
camera_depth: false en configs/xarm5_real.yaml (o depth: false en una cámara) el nodo abre solo el color y
read() devuelve una profundidad en cero, con la misma forma que antes, para no cambiar el protocolo ZMQ.
"""
import numpy as np


class ColorRealSenseCamera:
    def __init__(self, device_id: str, flip: bool = False, width: int = 640, height: int = 480,
                 timeout_ms: int = 5000):
        import pyrealsense2 as rs

        self._device_id = device_id
        self._flip = flip
        self._timeout_ms = timeout_ms
        self._pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(device_id)
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, 30)
        self._pipeline.start(config)

    def __repr__(self) -> str:
        return f"ColorRealSenseCamera(device_id={self._device_id})"

    def read(self, img_size=None) -> tuple[np.ndarray, np.ndarray]:
        """(color RGB HxWx3, profundidad HxWx1 uint16 en cero), como RealSenseCamera.read de gello."""
        import cv2

        frames = self._pipeline.wait_for_frames(self._timeout_ms)
        color = np.asanyarray(frames.get_color_frame().get_data())
        if img_size is not None:
            color = cv2.resize(color, img_size)
        image = color[:, :, ::-1]
        if self._flip:
            image = cv2.rotate(image, cv2.ROTATE_180)
        image = np.ascontiguousarray(image)
        return image, np.zeros((*image.shape[:2], 1), np.uint16)
