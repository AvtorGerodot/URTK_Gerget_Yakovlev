# -*- coding: utf-8 -*-
"""Модуль технического зрения: обнаружение коробки и декодирование QR-кода с координатами."""
import numpy as np

try:
    import cv2
    _QR_DETECTOR = cv2.QRCodeDetector()
except ImportError:
    cv2 = None
    _QR_DETECTOR = None


def parse_target_string(text):
    """Парсит строку вида '3.5, 2.0, 0.28' или 'target: 3.5, 2.0, 0.28' в кортеж (x, y, z)."""
    if not text:
        return None
    clean = text.replace('target:', '').strip()
    parts = [p.strip() for p in clean.split(',') if p.strip()]
    if len(parts) == 3:
        try:
            return float(parts[0]), float(parts[1]), float(parts[2])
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
    img_bgr = img_bgra[:, :, :3]

    if _QR_DETECTOR is not None:
        data, bbox, _ = _QR_DETECTOR.detectAndDecode(img_bgr)
        if bbox is not None and len(bbox) > 0:
            coords = parse_target_string(data)
            return True, coords

    return False, None


def read_box_target(camera, box_node=None):
    """Комбинированное чтение: сначала пытается прочитать QR-код с камеры,
    а при наличии узла коробки в Supervisor может проверить видимость и description."""
    detected, coords = decode_qr_from_camera(camera)
    if coords is not None:
        return True, coords

    # Резервный канал для отладки (если текстура QR слишком мелкая или нет cv2):
    if box_node is not None:
        desc_field = box_node.getField('description')
        if desc_field is not None:
            fallback_coords = parse_target_string(desc_field.getSFString())
            if fallback_coords is not None:
                return True, fallback_coords

    return detected, None