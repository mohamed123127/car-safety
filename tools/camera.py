#!/usr/bin/env python3
"""Sends frames of the Mac camera to the board and shows its answer on a preview window.

    ../.venv/bin/python tools/camera.py [camera_number] [url]
    q = quit, r = search the face again (after you moved)
"""
import sys, threading, time, urllib.error, urllib.request

import cv2

INTERVAL = 0.5  # seconds between two frames, at least
source = sys.argv[1] if len(sys.argv) > 1 else "0"
url = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8180"

latest = None  # (capture time in ms, 320x240 picture)
answer_text = "waiting for the board..."
detect = True  # search the face in the next frame
running = True
start = time.monotonic()


def send_frames():
    """Always sends the newest frame: frames taken while the board is busy are skipped."""
    global answer_text, detect
    last_t = None
    while running:
        frame = latest
        if frame is None or frame[0] == last_t:
            time.sleep(0.02)
            continue
        last_t, picture = frame
        sent = time.monotonic()
        headers = {"Content-Type": "image/jpeg", "X-Time": str(last_t), "X-Name": "camera"}
        asked = detect
        if asked:
            headers["X-Detect"] = "1"
        body = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        try:
            request = urllib.request.Request(f"{url}/frame", data=body, headers=headers)
            with urllib.request.urlopen(request, timeout=180) as answer:
                line = answer.read().decode().strip()
            if asked:
                detect = False
            fields = line.split(",")
            answer_text = f"{fields[3]}  closed: {fields[6]}  ({fields[8]} ms)"
            print(line)
        except urllib.error.HTTPError as error:
            answer_text = error.read().decode().strip()
            print(answer_text)
        except (OSError, IndexError) as error:
            answer_text = "cannot reach the board"
            print(f"{answer_text} ({error})")
            time.sleep(2)
        time.sleep(max(0, INTERVAL - (time.monotonic() - sent)))


camera = cv2.VideoCapture(int(source) if source.isdigit() else source)
if not camera.isOpened():
    sys.exit("Cannot open the camera. Allow it in System Settings > Privacy & Security > Camera.")
sender = threading.Thread(target=send_frames, daemon=True)
sender.start()
failures = 0
while True:
    ok, picture = camera.read()
    if not ok:
        failures += 1
        if failures > 100:
            print("The camera gives no picture.")
            break
        time.sleep(0.05)
        continue
    failures = 0
    # cut the middle 4:3 part (the board's shape), then shrink to 320x240
    h, w = picture.shape[:2]
    cw, ch = min(w, h * 4 // 3), min(h, w * 3 // 4)
    picture = picture[(h - ch) // 2:(h + ch) // 2, (w - cw) // 2:(w + cw) // 2]
    latest = (int((time.monotonic() - start) * 1000), cv2.resize(picture, (320, 240), interpolation=cv2.INTER_AREA))

    view = cv2.flip(cv2.resize(picture, (640, 480)), 1)  # mirrored, like a selfie
    color = (0, 0, 255) if answer_text.startswith("SLEEPY") else (0, 255, 0)
    cv2.putText(view, answer_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.imshow("driver camera", view)
    key = cv2.waitKey(30) & 0xFF
    if key in (ord("q"), 27):
        break
    if key == ord("r"):
        detect = True
running = False
camera.release()
cv2.destroyAllWindows()
