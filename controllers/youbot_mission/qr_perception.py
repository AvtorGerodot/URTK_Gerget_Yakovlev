"""Декодирование координат доставки по кадру камеры Webots."""
import math

import cv2
import numpy as np

_QR_DETECTOR = cv2.QRCodeDetector()


def parse_target_string(text):
    """Парсит строку вида '3.5, 2.0, 0.28' или 'target: 3.5, 2.0, 0.28' в кортеж (x, y, z)."""
    if not text:
        return None
    clean = text.replace('target:', '').strip()
    parts = clean.split(',')
    if len(parts) == 3:
        try:
            coordinates = tuple(map(float, parts))
            if all(map(math.isfinite, coordinates)):
                return coordinates
        except ValueError:
            return None
    return None


def decode_qr_from_camera(camera):
    """Считывает изображение с камеры Webots и ищет QR-код с координатами доставки.

    Возвращает:
      (detected: bool, target_xyz: tuple | None)
    """
    raw = camera.getImage()
    if not raw:
        return False, None

    w, h = camera.getWidth(), camera.getHeight()
    img_bgra = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4))
    gray = cv2.cvtColor(img_bgra, cv2.COLOR_BGRA2GRAY)
    # Область предъявления в центре кадра исключает QR соседних коробок.
    roi = gray[h // 5:4 * h // 5, w // 4:3 * w // 4]
    detected = False
    for image in (roi, cv2.threshold(roi, 75, 255, cv2.THRESH_BINARY)[1]):
        data, corners, _ = _QR_DETECTOR.detectAndDecode(image)
        detected |= corners is not None
        coordinates = parse_target_string(data)
        if coordinates is not None:
            return detected, coordinates
    return detected, None
