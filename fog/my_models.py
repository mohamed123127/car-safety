"""Fog perception: webcam frame -> 3 flags (eye closed, yawning, fatigued) using the 3 INT8 TFLite models.

From DriverMonitoring (moh-amine/DriverMonitoring, codex/restructured-edge-fog).
"""
import time
from pathlib import Path
import cv2
import numpy as np

try:
    from tensorflow.lite.python.interpreter import Interpreter
except ImportError:
    from ai_edge_litert.interpreter import Interpreter

THRESH = {"eye": 0.5, "mouth": 0.5, "driver": 0.5}   # probability of class 1 above this -> flag = 1
FLOAT_INPUT_PREPROCESS = "raw"                       # only used if a model has a float32 input

PREPROCESS_OVERRIDE = {"eye": None, "mouth": None, "driver": None}   # None = guess; or "raw" / "minus1_1" / "zero_one"
INVERT = {"eye": False, "mouth": False, "driver": False}             # True if class 1 means the OPPOSITE state


class TFLiteModel:
    def __init__(self, name, path):
        self.name = name
        self.it = Interpreter(model_path=path)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.h, self.w = int(self.inp["shape"][1]), int(self.inp["shape"][2])
        self.mode = PREPROCESS_OVERRIDE.get(name) or self._guess_preprocess()
        print(f"[{name}] input {self.w}x{self.h} {np.dtype(self.inp['dtype']).name} "
              f"quant={self.inp['quantization']} -> preprocess '{self.mode}'")

    def _guess_preprocess(self):
        """raw 0..255, [-1,1] or [0,1]: guessed from the input quantization scale."""
        if self.inp["dtype"] == np.float32:
            return FLOAT_INPUT_PREPROCESS
        scale = self.inp["quantization"][0]
        return "raw" if scale > 0.5 else ("minus1_1" if scale > 0.006 else "zero_one")

    def prob(self, bgr):
        """Probability of class 1 (eye closed / yawning / fatigued)."""
        x = cv2.cvtColor(cv2.resize(bgr, (self.w, self.h)), cv2.COLOR_BGR2RGB).astype(np.float32)
        if self.mode == "minus1_1":
            x = x / 127.5 - 1.0
        elif self.mode == "zero_one":
            x = x / 255.0
        if self.inp["dtype"] != np.float32:
            scale, zero = self.inp["quantization"]
            info = np.iinfo(self.inp["dtype"])
            x = np.clip(np.round(x / scale + zero), info.min, info.max).astype(self.inp["dtype"])
        self.it.set_tensor(self.inp["index"], x[None])
        self.it.invoke()
        y = self.it.get_tensor(self.out["index"]).astype(np.float32)
        if self.out["dtype"] != np.float32:
            scale, zero = self.out["quantization"]
            y = (y - zero) * scale
        p = float(y.ravel()[0])
        return 1.0 - p if INVERT.get(self.name) else p


MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "tflite"
eye_model = TFLiteModel("eye", str(MODEL_DIR / "eye_state_int8.tflite"))
mouth_model = TFLiteModel("mouth", str(MODEL_DIR / "mouth_state_int8.tflite"))
driver_model = TFLiteModel("driver", str(MODEL_DIR / "driver_state_int8.tflite"))
CASCADES = [cv2.CascadeClassifier(cv2.data.haarcascades + n)
            for n in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml")]
if any(c.empty() for c in CASCADES):
    raise SystemExit("Face detector files not found. Run:  pip install opencv-python==4.12.0.88")

_last_box, _miss = None, 0


def find_face(frame):
    """Face box (x, y, w, h). Smoothed over time, and kept for a few frames if the detector blinks."""
    global _last_box, _miss
    gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    box = None
    for cascade in CASCADES:
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(80, 80))
        if len(faces):
            box = np.array(max(faces, key=lambda b: b[2] * b[3]), dtype=float)
            break
    if box is not None:
        _last_box = box if _last_box is None else 0.6 * _last_box + 0.4 * box
        _miss = 0
    else:
        _miss += 1
        if _miss > 10:
            _last_box = None
    return None if _last_box is None else _last_box.astype(int)


def crops(frame, box):
    """Return the model-aligned face, left-eye, right-eye and mouth crops."""
    x, y, w, h = [int(v) for v in box]
    H, W = frame.shape[:2]

    def cut(cx, cy, side):
        x0, y0 = max(0, int(cx - side / 2)), max(0, int(cy - side / 2))
        x1, y1 = min(W, int(cx + side / 2)), min(H, int(cy + side / 2))
        return frame[y0:y1, x0:x1]

    face = cut(x + w / 2, y + h / 2, 1.6 * w)
    eye_l = cut(x + .32 * w, y + .38 * h, .34 * w)
    eye_r = cut(x + .68 * w, y + .38 * h, .34 * w)
    mouth = cut(x + .50 * w, y + .70 * h, .42 * w)
    return face, (eye_l, eye_r), mouth


def analyse(frame):
    """Returns dict: face box (or None), probabilities, flags, boxes of the crops, inference time in ms."""
    t0 = time.perf_counter()
    box = find_face(frame)
    if box is None:
        return {"face": None, "p": None, "flags": (0, 0, 0), "ms": (time.perf_counter() - t0) * 1000}
    face, (eye_l, eye_r), mouth = crops(frame, box)
    if min(face.size, eye_l.size, eye_r.size, mouth.size) == 0:
        return {"face": None, "p": None, "flags": (0, 0, 0), "ms": (time.perf_counter() - t0) * 1000}
    p = {"eye": (eye_model.prob(eye_l) + eye_model.prob(eye_r)) / 2,
         "mouth": mouth_model.prob(mouth), "driver": driver_model.prob(face)}
    flags = (int(p["eye"] > THRESH["eye"]), int(p["mouth"] > THRESH["mouth"]), int(p["driver"] > THRESH["driver"]))
    return {"face": box, "p": p, "flags": flags, "crops": (face, eye_l, eye_r, mouth),
            "ms": (time.perf_counter() - t0) * 1000}


def run_models(frame):
    return analyse(frame)["flags"]
