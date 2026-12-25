#!/usr/bin/env python3
"""Sends the JPG photos of a folder to the board, in name order, as if a camera took one every INTERVAL ms.

    python3 tools/send_frames.py photos [interval_ms] [url]
"""
import os, re, shutil, subprocess, sys, tempfile, time, urllib.error, urllib.parse, urllib.request


def small_jpg(path):
    """The photo at most 320 pixels wide or high, made with macOS sips. The original file is not changed."""
    if not shutil.which("sips"):
        with open(path, "rb") as f:
            return f.read()
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "small.jpg")
        source = path
        with open(path, "rb") as f:
            progressive = b"\xff\xc2" in f.read()
        if progressive:  # the board needs baseline: going through BMP removes the progressive coding
            source = os.path.join(tmp, "photo.bmp")
            subprocess.run(["sips", "-s", "format", "bmp", path, "--out", source], capture_output=True, check=True)
        subprocess.run(["sips", "-Z", "320", "-s", "format", "jpeg", source, "--out", out], capture_output=True, check=True)
        with open(out, "rb") as f:
            return f.read()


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
