import cv2
import numpy as np


def demo_frame(elapsed, now):
    image = np.full((720, 1280, 3), (69, 73, 78), np.uint8)
    for x in (65, 340, 615, 890, 1165):
        cv2.rectangle(image, (x, 70), (x + 170, 460), (112, 109, 105), -1)
        cv2.line(image, (x + 85, 70), (x + 85, 460), (44, 48, 51), 8)
    cv2.rectangle(image, (0, 510), (1280, 720), (43, 48, 53), -1)
    for x in range(-500, 1800, 210):
        cv2.line(image, (640, 490), (x, 720), (62, 66, 69), 1)
    tracks = []
    for index, (cx, cy, radius) in enumerate([(465 + 65 * np.sin(elapsed * 0.4), 270, 47), (920 + 35 * np.cos(elapsed * 0.35), 310, 35)]):
        cx = int(cx)
        cv2.ellipse(image, (cx, cy + 200), (radius * 2, radius * 4), 0, 180, 360, (30, 33, 36), -1)
        cv2.circle(image, (cx, cy), radius, (117, 128, 137), -1)
        side = radius * 3.2
        admin = index == 0 and elapsed > 2
        tracks.append({"id": index + 1, "box": [cx - side / 2, cy - side * 0.53, cx + side / 2, cy + side * 0.47], "role": "ADMIN" if admin else None, "name": "ADMIN" if admin else None, "age": elapsed, "missing": 0, "changed_at": now - elapsed + 2 if admin else 0, "face": True, "verified": False})
    return image, tracks
