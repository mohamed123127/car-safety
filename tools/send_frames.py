#!/usr/bin/env python3
"""Sends the JPG photos of a folder to the board, in name order, as if a camera took one every INTERVAL ms.

    python3 tools/send_frames.py photos [interval_ms] [url]
"""
import os, re, sys, time, urllib.error, urllib.parse, urllib.request

import cv2
import numpy as np


def small_jpg(path):
    """Resize/re-encode for the board (320 px max, 512 KB max)."""
    with open(path, "rb") as fh:
        encoded = np.frombuffer(fh.read(), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")

    height, width = image.shape[:2]
    scale = min(1.0, 320 / max(width, height))
    if scale < 1.0:
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)

    while True:
        ok, result = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok and len(result) <= 512 * 1024:
            return result.tobytes()
        height, width = image.shape[:2]
        if max(width, height) <= 64:
            raise ValueError(f"Could not compress image below 512 KB: {path}")
        image = cv2.resize(image, (max(1, round(width * 0.8)), max(1, round(height * 0.8))),
                           interpolation=cv2.INTER_AREA)


folder = sys.argv[1] if len(sys.argv) > 1 else "photos"
interval = int(sys.argv[2]) if len(sys.argv) > 2 else 500
url = sys.argv[3] if len(sys.argv) > 3 else "http://localhost:8180"

# name order with numbers compared as numbers: frame2 comes before frame10
names = sorted((n for n in os.listdir(folder) if n.lower().endswith((".jpg", ".jpeg"))),
               key=lambda n: [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", n)])
if not names:
    sys.exit(f"No JPG photos in {folder}")
for i, name in enumerate(names):
    started = time.time()
    body = small_jpg(os.path.join(folder, name))
    # X-Time is the time the photo stands for, so a slow board does not change the sleep detection
    headers = {"Content-Type": "image/jpeg", "X-Time": str(i * interval), "X-Name": urllib.parse.quote(name)}
    if i == 0:
        headers["X-Detect"] = "1"  # a new run: do not reuse the eye positions of the previous one
    request = urllib.request.Request(f"{url}/frame", data=body, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=180) as answer:
            print(answer.read().decode().strip())
    except urllib.error.HTTPError as error:
        print(f"{name}: {error.read().decode().strip()}")
    except OSError as error:
        sys.exit(f"{name}: cannot reach the board ({error})")
    time.sleep(max(0, interval / 1000 - (time.time() - started)))
