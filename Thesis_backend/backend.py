import atexit
import signal
import re
import cv2
import time
import threading
import os
import json
import hashlib
import shutil
import numpy as np
import requests
from collections import deque
from datetime import datetime
from flask import Flask, Response, render_template_string, jsonify, request
from werkzeug.exceptions import HTTPException
from ultralytics import YOLO
from supabase import create_client, Client

# ======================================================================
# Setup
# ======================================================================
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # reject uploads > 10 MB

# ---------- Model (downloaded from a Google Drive FOLDER) ----------
# 1) In Google Drive: right-click the folder that contains best.pt
#    -> Share -> "Anyone with the link".
# 2) Set MODEL_FOLDER_URL on Railway (or paste the folder link below).
#    It looks like: https://drive.google.com/drive/folders/XXXXXXXXXXXX
# If MODEL_FOLDER_URL is not set, the old single-file MODEL_URL is used instead.
MODEL_DIR = os.environ.get("MODEL_DIR", "models")          # local folder on the server
MODEL_NAME = os.environ.get("MODEL_NAME", "best.pt")
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)
MODEL_FOLDER_URL = os.environ.get(
    "MODEL_FOLDER_URL", "https://drive.google.com/drive/folders/1EXovnbKXD-91_cK-oRhX3ozvuxzDHrn_?usp=drive_link"
).strip()
MODEL_URL = os.environ.get(
    "MODEL_URL", "https://drive.google.com/file/d/1UdOJwjaNQ62hagbMkpn-SK6OqOGOcwaN/view?usp=sharing"
).strip()
FORCE_REDOWNLOAD = os.environ.get("FORCE_REDOWNLOAD", "0") == "1"


def _looks_like_model(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(512).lstrip().lower()
    return size > 100_000 and not head.startswith((b"<!doctype", b"<html"))


def ensure_model_file():
    """Downloads the Drive folder, finds MODEL_NAME inside it (any subfolder),
    and moves it to MODEL_DIR/MODEL_NAME. Falls back to the single-file
    MODEL_URL if no folder link is set."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    if os.path.exists(MODEL_PATH) and _looks_like_model(MODEL_PATH) and not FORCE_REDOWNLOAD:
        print(f"[Model] Using existing file: {MODEL_PATH}")
        return

    have_folder = bool(MODEL_FOLDER_URL) and "PASTE_YOUR" not in MODEL_FOLDER_URL
    have_file_url = bool(MODEL_URL) and not MODEL_URL.startswith("PASTE_YOUR")
    if not have_folder and not have_file_url:
        print("[Model] No MODEL_FOLDER_URL / MODEL_URL set and no local model file found.")
        return

    try:
        import gdown
    except ImportError:
        raise RuntimeError("gdown is not installed. Add 'gdown' to requirements.txt")

    if have_folder:
        print("[Model] Downloading Drive folder...")
        tmp_dir = os.path.join(MODEL_DIR, "_download")
        shutil.rmtree(tmp_dir, ignore_errors=True)

        files = gdown.download_folder(url=MODEL_FOLDER_URL, output=tmp_dir,
                                      quiet=False, use_cookies=False)
        if not files:
            raise RuntimeError("Drive folder download failed. Share the folder as "
                               "'Anyone with the link' and check the URL.")

        matches = [f for f in files if os.path.basename(f).lower() == MODEL_NAME.lower()]
        if not matches:
            raise RuntimeError(f"'{MODEL_NAME}' not found in the Drive folder. "
                               f"Files found: {[os.path.basename(f) for f in files]}")
        if len(matches) > 1:
            print(f"[Model] WARNING: {len(matches)} files named {MODEL_NAME}; using {matches[0]}")

        src = matches[0]
        if not _looks_like_model(src):
            raise RuntimeError("Downloaded file is not a model (Drive returned a web page).")

        os.replace(src, MODEL_PATH)
        shutil.rmtree(tmp_dir, ignore_errors=True)
    else:
        print("[Model] No folder link set. Downloading single file from MODEL_URL...")
        tmp_path = MODEL_PATH + ".part"
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        out = gdown.download(MODEL_URL, tmp_path, quiet=False, fuzzy=True)
        if not out or not os.path.exists(tmp_path):
            raise RuntimeError("Google Drive download failed. Make sure the file is shared as "
                               "'Anyone with the link'.")
        if not _looks_like_model(tmp_path):
            os.remove(tmp_path)
            raise RuntimeError("Downloaded file is not a model (Drive returned a web page).")
        os.replace(tmp_path, MODEL_PATH)

    print(f"[Model] Ready: {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1_048_576:.1f} MB)")


def model_fingerprint(path):
    """Size, modified time and SHA-256 prefix, so you can confirm WHICH best.pt is loaded."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    st = os.stat(path)
    return {
        "path": os.path.abspath(path),
        "size_mb": round(st.st_size / 1_048_576, 2),
        "modified": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
        "sha256": h.hexdigest()[:16],
    }


ensure_model_file()

try:
    model = YOLO(MODEL_PATH)
except Exception as e:
    print(f"[Model] FATAL: could not load '{MODEL_PATH}': {type(e).__name__}: {e}")
    raise
MODEL_INFO = model_fingerprint(MODEL_PATH)
print(f"[Model] Loaded: {MODEL_INFO}")
print(f"This model can detect: {model.names}")

ESP32_CAM_URL = os.environ.get("ESP32_CAM_URL", "http://192.168.1.119:81/stream")
ENABLE_LAN_READER = os.environ.get("ENABLE_LAN_READER", "0") == "1"

# Optional shared secret so random internet traffic cannot spoof ESP32 frames.
# Set CAM_PUSH_TOKEN in both ESP32 code and Railway env vars if desired.
CAM_PUSH_TOKEN = os.environ.get("CAM_PUSH_TOKEN", "")

# ---------- CCTV mode (stream never goes offline by itself) ----------
# CAM_ONLINE_TIMEOUT only affects the "online/offline" status text. It never
# closes the stream.
CAM_ONLINE_TIMEOUT = float(os.environ.get("CAM_ONLINE_TIMEOUT", "30"))
CLIENT_IDLE_TIMEOUT = 0  # unused now: the stream never ends because of a missing frame

# CCTV mode: the session keeps running even when nobody is watching.
# It ends ONLY via POST /session/end (or /stream/stop) or when the app exits
# (SIGTERM / SIGINT / atexit).
KEEP_STREAM_ALIVE = os.environ.get("KEEP_STREAM_ALIVE", "1") == "1"
KEEPALIVE_INTERVAL = 1.0  # seconds between repeated frames while the camera is silent
stream_epoch = 0          # bumped by end_stream() so every open /video_feed closes itself

# Only used when KEEP_STREAM_ALIVE=0: how long to keep the session alive after
# the last viewer disconnects.
SESSION_GRACE_SECONDS = float(os.environ.get("SESSION_GRACE_SECONDS", "15"))

# ---------- Supabase ----------
# Railway variables SUPABASE_URL / SUPABASE_KEY override the defaults below.
SUPABASE_URL = os.environ.get(
    "SUPABASE_URL", "https://cngaceeugndbtzsbwbuh.supabase.co"
)
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "sb_publishable_cDVw_O0IDnLoNO1JqB_Xew_oUORz2YL")
if not SUPABASE_KEY:
    print("[Supabase] WARNING: SUPABASE_KEY not set - detections will NOT be saved.")

TABLE_LIVE = "live_sessions"
TABLE_SCAN = "scheduled_scans"
SNAPSHOT_BUCKET = "session_snapshots"

# Diseases that are NOT one of the 4 standard classes are always counted in
# total_diseases_detected. To also store them in their own column, create an
# integer column "other_disease_count" (default 0) in BOTH tables, then set
# SAVE_OTHER_DISEASE_COLUMN=1. Leave it at 0 until the column exists, or the
# inserts will fail.
SAVE_OTHER_DISEASE_COLUMN = os.environ.get("SAVE_OTHER_DISEASE_COLUMN", "0") == "1"

supabase: Client = None
if SUPABASE_KEY:
    try:
        supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
        print("[Supabase] Connected.")
    except Exception as e:
        print(f"[Supabase] Init failed: {e}")

# ---------- Tuning ----------
INFER_INTERVAL = float(os.environ.get("INFER_INTERVAL", "0.0"))  # 0 = run as fast as the model allows
INFER_IMGSZ = int(os.environ.get("INFER_IMGSZ", "640"))  # 640 = more detail (small/sick plants), 416/320 = faster
JPEG_QUALITY = 75
MEMORY_TIME = 15.0
CHUNK_SIZE = 8192
IOU_MATCH_THRESHOLD = 0.30  # was 0.15: too low, different plants got merged into one track
# A box appears after it has been seen this many times. 1 = show immediately.
MIN_FRAMES_TO_CONFIRM = int(os.environ.get("MIN_FRAMES_TO_CONFIRM", "1"))

# ---------- Lettuce filter ----------
# STRICT_FILTER=0 (default): only a confidence check is applied. Every detection
#   above the floor gets a box.
# STRICT_FILTER=1: also applies size / shape / green-ratio / edge-density checks.
STRICT_FILTER = False  # HARD-CODED: ignores any Railway variable

# Do NOT use class-agnostic NMS: it throws away every overlapping box of a
# different class, so the model can never show "healthy" and "disease" candidates
# side by side.
AGNOSTIC_NMS = os.environ.get("AGNOSTIC_NMS", "0") == "1"
# If a healthy box and a disease box cover the same plant, the disease label must
# beat the healthy one by at least this much confidence, otherwise "healthy" wins.
DISEASE_MARGIN = float(os.environ.get("DISEASE_MARGIN", "0.10"))
# Two boxes count as "the same object" for the healthy-vs-disease comparison when
# their IoU is at least this. (A small diseased-leaf box inside a big healthy-plant
# box is NOT the same object, so both are kept.)
SAME_OBJECT_IOU = float(os.environ.get("SAME_OBJECT_IOU", "0.50"))

# Prints raw model output once per second so you can see what the model sees.
DEBUG_DETECT = os.environ.get("DEBUG_DETECT", "1") == "1"

CONF_THRESHOLD = float(os.environ.get("CONF_THRESHOLD", "0.10"))  # model-level floor (must be <= the two below)
MIN_CONF_HEALTHY = 0.20  # HARD-CODED: ignores any Railway variable
# Was 0.50, which hid real diseased leaves in dark frames (they score ~0.3-0.6).
# Raise it again if you start seeing false disease boxes on healthy lettuce.
MIN_CONF_DISEASE = 0.10  # HARD-CODED: ignores any Railway variable
# Per-class overrides. Any class not listed here (healthy aside) uses
# MIN_CONF_DISEASE automatically.
CLASS_MIN_CONF = {
    "healthy": MIN_CONF_HEALTHY,
    "downy mildew": MIN_CONF_DISEASE,
    "powdery mildew": MIN_CONF_DISEASE,
    "bacterial leaf spot": MIN_CONF_DISEASE,
}
MIN_FRAME_SIDE = 64                      # reject tiny / corrupt images
# The settings below are only used when STRICT_FILTER=1
MIN_SCENE_GREEN_RATIO = float(os.environ.get("MIN_SCENE_GREEN_RATIO", "0.05"))
MIN_BOX_AREA_RATIO = float(os.environ.get("MIN_BOX_AREA_RATIO", "0.01"))
MAX_BOX_AREA_RATIO = float(os.environ.get("MAX_BOX_AREA_RATIO", "0.90"))
MIN_ASPECT, MAX_ASPECT = 0.4, 2.5
MIN_GREEN_HEALTHY = float(os.environ.get("MIN_GREEN_HEALTHY", "0.40"))
MIN_GREEN_DISEASED = float(os.environ.get("MIN_GREEN_DISEASED", "0.15"))
MIN_EDGE_DENSITY = float(os.environ.get("MIN_EDGE_DENSITY", "0.04"))

SESSION_FLUSH_INTERVAL = 60  # seconds (optional periodic flush if enabled)
ENABLE_PERIODIC_FLUSH = os.environ.get("ENABLE_PERIODIC_FLUSH", "0") == "1"
MIN_CONFIRMED_TO_SAVE = 1

# ---------- Box smoothing / display tuning ----------
SMOOTH_DURATION = 0.12   # seconds a box takes to glide to its newest position
BOX_EMA_ALPHA = 0.8      # 0..1, higher = follows new detections faster, lower = steadier
CONF_EMA_ALPHA = 0.3     # smoothing for the confidence number in the label
FADE_IN_SECONDS = 0.12   # new boxes fade in instead of popping
FADE_OUT_SECONDS = 2.0   # boxes fade out over the last seconds of MEMORY_TIME
STALE_AFTER = 1.0        # seconds without a fresh detection -> thinner "remembered" box
DEDUPE_IOU = 0.70        # overlapping detections above this are merged (keeps best conf)
ANNOTATED_SNAPSHOT_EVERY = 2.0  # seconds between cached annotated frames

# ---------- Latency compensation (motion prediction) ----------
MAX_EXTRAPOLATE = 0.50   # max seconds to project ahead
VEL_EMA_ALPHA = 0.5      # smoothing of the velocity estimate
VEL_DEADZONE = 20.0      # px/s below this is treated as "not moving" (kills jitter drift)
VEL_MAX = 500.0          # px/s sanity cap

# ---------- Colors & class-name handling ----------
# BGR colors. The 4 standard classes have fixed colors; every OTHER class that
# exists in your best.pt is given a color automatically from EXTRA_COLORS.
COLOR_MAP = {
    "healthy": (0, 255, 0),
    "downy mildew": (0, 165, 255),
    "powdery mildew": (128, 0, 128),
    "bacterial leaf spot": (0, 0, 255),
}
EXTRA_COLORS = [
    (255, 128, 0),    # blue-ish
    (0, 255, 255),    # yellow
    (255, 0, 255),    # magenta
    (255, 255, 0),    # cyan
    (0, 128, 255),    # orange
    (128, 128, 0),    # teal
    (180, 105, 255),  # pink
    (0, 215, 255),    # gold
]
DEFAULT_COLOR = (200, 200, 200)

# Other spellings the model might use, mapped to canonical names.
CLASS_ALIASES = {
    "healthy lettuce": "healthy",
    "lettuce healthy": "healthy",
    "bacterial spot": "bacterial leaf spot",
    "bacterial leafspot": "bacterial leaf spot",
    "bacterial": "bacterial leaf spot",
    "downy": "downy mildew",
    "powdery": "powdery mildew",
}


def normalize_name(raw) -> str:
    """'Downy_Mildew', 'downy-mildew', ' Downy  Mildew ' -> 'downy mildew'."""
    n = re.sub(r"[\s_\-]+", " ", str(raw).strip().lower())
    return CLASS_ALIASES.get(n, n)


def class_name_of(cls_id) -> str:
    return normalize_name(model.names.get(cls_id, ""))


def get_class_color(class_name: str):
    return COLOR_MAP.get(class_name.strip().lower(), DEFAULT_COLOR)


# Register EVERY class the model knows, so each one is boxed, colored and counted.
_mapped = {i: class_name_of(i) for i in model.names}
print(f"[Model] Normalized class names: {_mapped}")

_extra_i = 0
for _cid, _n in _mapped.items():
    if _n and _n not in COLOR_MAP:
        COLOR_MAP[_n] = EXTRA_COLORS[_extra_i % len(EXTRA_COLORS)]
        _extra_i += 1
        print(f"[Model] New class '{_n}' registered as a disease (counted in totals).")

VALID_CLASSES = {name.lower() for name in COLOR_MAP.keys()}

# Class id of "healthy" in your model (used when a disease label fails the color check).
HEALTHY_CLS_ID = next((i for i, n in _mapped.items() if n == "healthy"), None)

if "healthy" not in {n for n in _mapped.values()}:
    print("[Model] NOTE: your model has no 'healthy' class. Every detection will "
          "be counted as a disease.")

# The 4 standard classes that have their own Supabase columns.
STANDARD_CLASSES = {"healthy", "downy mildew", "powdery mildew", "bacterial leaf spot"}

GREEN_LO = np.array([25, 35, 25])
GREEN_HI = np.array([95, 255, 255])

_last_reject_log = 0.0


def _log_reject(reason: str):
    """Rate-limited log so rejected detections don't flood the console."""
    global _last_reject_log
    now = time.time()
    if now - _last_reject_log >= 2.0:
        _last_reject_log = now
        print(f"[Filter] Rejected: {reason}")


def is_valid_frame(frame) -> bool:
    """Guards against corrupt / empty / wrongly shaped images."""
    return (
        isinstance(frame, np.ndarray)
        and frame.ndim == 3
        and frame.shape[2] == 3
        and frame.shape[0] >= MIN_FRAME_SIDE
        and frame.shape[1] >= MIN_FRAME_SIDE
    )


def frame_has_plant_scene(frame) -> bool:
    """Scene gate (strict mode only): skip detection if the frame has almost no green."""
    if not STRICT_FILTER:
        return True
    try:
        small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, GREEN_LO, GREEN_HI)
        ratio = cv2.countNonZero(mask) / float(mask.size)
        if ratio < MIN_SCENE_GREEN_RATIO:
            _log_reject(f"scene has no plant foliage (green {ratio:.3f})")
            return False
        return True
    except Exception:
        return True  # never block on a filter crash


# ---------- Disease color check ----------
# A box labelled bacterial leaf spot / downy mildew must actually contain lesion
# colors (brown / yellow-brown). A box of clean green lettuce has ~0% of them, so
# it is relabelled "healthy" instead. Measured on your screenshot: the healthy
# lettuce had 0.00 lesion pixels, the real brown spot had 0.25+.
# Set DISEASE_COLOR_CHECK=0 to turn this off.
# Now OFF by default: in dark ESP32-CAM frames the brown pixels fall outside the HSV
# range, so real diseased leaves were being relabelled "healthy". Set to 1 to re-enable.
DISEASE_COLOR_CHECK = False  # HARD-CODED: ignores any Railway variable
MIN_LESION_RATIO = float(os.environ.get("MIN_LESION_RATIO", "0.03"))
LESION_CHECK_CLASSES = {"bacterial leaf spot", "downy mildew"}
LESION_LO = np.array([5, 50, 50])
LESION_HI = np.array([34, 255, 255])


def lesion_ratio(frame, box):
    """Fraction of the box covered by brown / yellow-brown pixels. None on error."""
    try:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        x1 = max(0, min(int(x1), w - 1)); x2 = max(0, min(int(x2), w))
        y1 = max(0, min(int(y1), h - 1)); y2 = max(0, min(int(y2), h))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, LESION_LO, LESION_HI)
        return cv2.countNonZero(mask) / float(mask.shape[0] * mask.shape[1])
    except Exception:
        return None


def validate_lettuce_detection(frame, box, conf, class_name):
    """
    Returns (ok, reason).
    Always: per-class confidence floor.
    Only when STRICT_FILTER=1: box size/shape, green ratio, and edge density.
    """
    try:
        default_min = MIN_CONF_HEALTHY if class_name == "healthy" else MIN_CONF_DISEASE
        min_conf = CLASS_MIN_CONF.get(class_name, default_min)
        if conf < min_conf:
            return False, f"{class_name} conf {conf:.2f} < {min_conf:.2f}"

        if not STRICT_FILTER:
            return True, "ok"

        x1, y1, x2, y2 = box
        h, w = frame.shape[:2]
        x1 = max(0, min(int(x1), w - 1))
        x2 = max(0, min(int(x2), w))
        y1 = max(0, min(int(y1), h - 1))
        y2 = max(0, min(int(y2), h))
        bw, bh = x2 - x1, y2 - y1
        if bw <= 8 or bh <= 8:
            return False, "box too small"

        area_ratio = (bw * bh) / float(w * h)
        if area_ratio < MIN_BOX_AREA_RATIO:
            return False, f"box area {area_ratio:.3f} too small"
        if area_ratio > MAX_BOX_AREA_RATIO:
            return False, f"box area {area_ratio:.3f} too large"

        aspect = bw / float(bh)
        if aspect < MIN_ASPECT or aspect > MAX_ASPECT:
            return False, f"aspect {aspect:.2f} not plant-like"

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return False, "empty crop"

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        green = cv2.countNonZero(cv2.inRange(hsv, GREEN_LO, GREEN_HI)) / float(bw * bh)
        min_green = MIN_GREEN_HEALTHY if class_name == "healthy" else MIN_GREEN_DISEASED
        if green < min_green:
            return False, f"{class_name} green {green:.2f} < {min_green:.2f}"

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        scale = 160.0 / max(bw, bh)
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(gray, 50, 130)
        edge_density = cv2.countNonZero(edges) / float(edges.size)
        if edge_density < MIN_EDGE_DENSITY:
            return False, f"not curly: edge density {edge_density:.3f} < {MIN_EDGE_DENSITY:.3f}"

        return True, "ok"
    except Exception as e:
        # Don't throw away a real detection because the filter itself crashed.
        return True, f"validation error ignored ({type(e).__name__})"


def health_label_for(diseased: int) -> str:
    if diseased == 0:
        return "Healthy (100%)"
    if diseased <= 2:
        return "Mild Infection"
    if diseased <= 4:
        return "Moderate Infection"
    return "Severe Infection"


def split_counts(counts):
    """From a {class: count} dict -> the numbers every save/notification needs.
    'diseased' includes EVERY non-healthy class, including diseases that are not
    one of the 4 standard ones."""
    healthy = counts.get("healthy", 0)
    powdery = counts.get("powdery mildew", 0)
    downy = counts.get("downy mildew", 0)
    bacterial = counts.get("bacterial leaf spot", 0)
    other = sum(c for n, c in counts.items() if n not in STANDARD_CLASSES)
    diseased = powdery + downy + bacterial + other
    return healthy, powdery, downy, bacterial, other, diseased


def build_db_row(counts, avg_conf, duration=None):
    """Builds the dict that is inserted into Supabase."""
    healthy, powdery, downy, bacterial, other, diseased = split_counts(counts)
    row = {
        "overall_health": health_label_for(diseased),
        "overall_confidence": round(avg_conf, 4),
        "healthy_count": healthy,
        "powdery_mildew_count": powdery,
        "downy_mildew_count": downy,
        "bacterial_leaf_spot_count": bacterial,
        "total_diseases_detected": diseased,
        "total_unique_plants": healthy + diseased,
    }
    if duration is not None:
        row["session_duration_seconds"] = duration
    if SAVE_OTHER_DISEASE_COLUMN:
        row["other_disease_count"] = other
    return row


# ======================================================================
# Shared state
# ======================================================================
latest_frame = None
latest_frame_ts = 0.0  # when the newest frame arrived (capture time)
last_annotated_frame = None
frame_lock = threading.Lock()
frame_id = 0
last_frame_push_time = 0.0
pushed_frames_count = 0

model_lock = threading.Lock()

notif_lock = threading.Lock()
notifications = deque(maxlen=200)

NOTIF_FILE = "notif_state.json"


def _load_notif_counter():
    try:
        with open(NOTIF_FILE, "r") as f:
            return int(json.load(f).get("counter", 0))
    except Exception:
        return 0


notif_counter = _load_notif_counter()


def _save_notif_counter():
    try:
        with open(NOTIF_FILE, "w") as f:
            json.dump({"counter": notif_counter}, f)
    except Exception:
        pass


def is_camera_online() -> bool:
    with frame_lock:
        if latest_frame is None or last_frame_push_time == 0.0:
            return False
        return (time.time() - last_frame_push_time) <= CAM_ONLINE_TIMEOUT


# Latest raw model output + why each detection was kept/rejected (/api/debug)
debug_lock = threading.Lock()
debug_info = {"time": None, "frame_shape": None, "raw_count": 0,
              "kept_count": 0, "detections": []}
_last_debug_print = 0.0


# ======================================================================
# Session state
# ======================================================================
session_lock = threading.Lock()
session_active = False
session_saved = False
session_start_time = None
_shutting_down = False
_end_timer = None
_end_timer_lock = threading.Lock()


# ======================================================================
# Tracker
# ======================================================================
class Track:
    __slots__ = (
        "track_id", "cls_votes", "box", "last_seen", "last_conf",
        "first_seen", "smooth_conf", "anim",
    )

    def __init__(self, track_id, cls_id, conf, box, now, frame_ts):
        self.track_id = track_id
        self.cls_votes = {cls_id: {"count": 1, "conf_sum": float(conf)}}
        self.box = box  # raw last detection (used for matching)
        self.last_seen = now
        self.last_conf = float(conf)
        self.first_seen = now
        self.smooth_conf = float(conf)
        fb = tuple(float(v) for v in box)
        # anim = (start_box, target_box, start_time, velocity(px/s), frame_ts)
        self.anim = (fb, fb, now, (0.0, 0.0), frame_ts)

    @staticmethod
    def _offset(vel, now, frame_ts):
        """How far the plant has probably moved since the detection frame."""
        dt = now - frame_ts
        dt = 0.0 if dt < 0.0 else MAX_EXTRAPOLATE if dt > MAX_EXTRAPOLATE else dt
        dx, dy = vel[0] * dt, vel[1] * dt
        return (dx, dy, dx, dy)

    def current_box(self, now):
        """Smoothly interpolated + motion-compensated box for drawing at `now`."""
        prev, target, t0, vel, fts = self.anim
        t = (now - t0) / SMOOTH_DURATION
        t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
        t = t * t * (3.0 - 2.0 * t)  # smoothstep easing
        off = self._offset(vel, now, fts)
        return tuple(
            int(round(p + (q - p) * t + o)) for p, q, o in zip(prev, target, off)
        )

    def update(self, cls_id, conf, box, now, frame_ts):
        shown = self.current_box(now)  # where the box is drawn right now
        _, old_target, _, old_vel, old_fts = self.anim

        # --- velocity estimate from consecutive raw detections ---
        vel = old_vel
        dt = frame_ts - old_fts
        if 0.02 < dt < 1.0:
            ocx = (self.box[0] + self.box[2]) / 2.0
            ocy = (self.box[1] + self.box[3]) / 2.0
            ncx = (box[0] + box[2]) / 2.0
            ncy = (box[1] + box[3]) / 2.0
            vx = max(-VEL_MAX, min(VEL_MAX, (ncx - ocx) / dt))
            vy = max(-VEL_MAX, min(VEL_MAX, (ncy - ocy) / dt))
            vx = (1.0 - VEL_EMA_ALPHA) * old_vel[0] + VEL_EMA_ALPHA * vx
            vy = (1.0 - VEL_EMA_ALPHA) * old_vel[1] + VEL_EMA_ALPHA * vy
            if (vx * vx + vy * vy) ** 0.5 < VEL_DEADZONE:
                vx = vy = 0.0
            vel = (vx, vy)
        elif dt >= 1.0:
            vel = (0.0, 0.0)  # track was lost for a while: don't extrapolate

        new_target = tuple(
            BOX_EMA_ALPHA * float(r) + (1.0 - BOX_EMA_ALPHA) * o
            for r, o in zip(box, old_target)
        )
        # Start gliding from the position currently on screen -> no visual jumps.
        off_new = self._offset(vel, now, frame_ts)
        start = tuple(float(s) - o for s, o in zip(shown, off_new))
        self.anim = (start, new_target, now, vel, frame_ts)

        self.box = box
        self.last_seen = now
        self.last_conf = float(conf)
        self.smooth_conf = (
            (1.0 - CONF_EMA_ALPHA) * self.smooth_conf + CONF_EMA_ALPHA * float(conf)
        )
        v = self.cls_votes.get(cls_id)
        if v is None:
            self.cls_votes[cls_id] = {"count": 1, "conf_sum": float(conf)}
        else:
            v["count"] += 1
            v["conf_sum"] += float(conf)

    def total_seen(self):
        return sum(v["count"] for v in self.cls_votes.values())

    def best_class(self):
        return max(
            self.cls_votes.items(),
            key=lambda kv: (kv[1]["count"], kv[1]["conf_sum"]),
        )[0]

    def best_confidence(self):
        _, stats = max(
            self.cls_votes.items(),
            key=lambda kv: (kv[1]["count"], kv[1]["conf_sum"]),
        )
        return stats["conf_sum"] / stats["count"]

    def confirmed(self):
        return self.total_seen() >= MIN_FRAMES_TO_CONFIRM


tracks = []
tracks_lock = threading.Lock()
next_track_id = 1


def compute_iou(a, b):
    xA = max(a[0], b[0])
    yA = max(a[1], b[1])
    xB = min(a[2], b[2])
    yB = min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (a[2] - a[0]) * (a[3] - a[1])
    areaB = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(areaA + areaB - inter + 1e-6)


def containment(a, b):
    """How much of the SMALLER box lies inside the other box (0..1).
    Unlike IoU, a small box fully inside a big box scores ~1.0."""
    xA = max(a[0], b[0]); yA = max(a[1], b[1])
    xB = min(a[2], b[2]); yB = min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (smaller + 1e-6)


# Every class except "healthy" is a disease (includes your own custom diseases).
DISEASE_CLASSES = VALID_CLASSES - {"healthy"}


def resolve_healthy_vs_disease(dets):
    """For two boxes on the SAME object (IoU >= SAME_OBJECT_IOU) where one says healthy
    and the other says a disease: keep the disease only if it is clearly more confident.
    A small diseased-leaf box sitting inside a big healthy-plant box is a different
    object, so both are kept (previously the healthy plant box was silently deleted)."""
    out = []
    for d in dets:
        drop = False
        d_dis = d["name"] in DISEASE_CLASSES
        d_healthy = d["name"] == "healthy"
        for o in dets:
            if o is d or compute_iou(d["box"], o["box"]) < SAME_OBJECT_IOU:
                continue
            o_dis = o["name"] in DISEASE_CLASSES
            o_healthy = o["name"] == "healthy"
            if d_dis and o_healthy and d["conf"] < o["conf"] + DISEASE_MARGIN:
                drop = True      # disease claim is not clearly stronger than healthy
            elif d_healthy and o_dis and o["conf"] >= d["conf"] + DISEASE_MARGIN:
                drop = True      # healthy loses to a clearly stronger disease claim
        if not drop:
            out.append(d)
    return out


def dedupe_detections(dets):
    """Drops duplicate overlapping boxes so only one box is shown per plant."""
    kept = []
    for d in sorted(dets, key=lambda x: x["conf"], reverse=True):
        if all(compute_iou(d["box"], k["box"]) < DEDUPE_IOU for k in kept):
            kept.append(d)
    return kept


def tracker_update(detections, now, frame_ts=None):
    """Global best-first matching so boxes keep the same ID instead of swapping."""
    global next_track_id
    if frame_ts is None:
        frame_ts = now
    with tracks_lock:
        pairs = []
        for di, det in enumerate(detections):
            for ti, tr in enumerate(tracks):
                iou = compute_iou(tr.box, det["box"])
                if iou > IOU_MATCH_THRESHOLD:
                    pairs.append((iou, di, ti))
        pairs.sort(reverse=True)

        used_d, used_t = set(), set()
        for _iou, di, ti in pairs:
            if di in used_d or ti in used_t:
                continue
            det = detections[di]
            tracks[ti].update(det["cls_id"], det["conf"], det["box"], now, frame_ts)
            used_d.add(di)
            used_t.add(ti)

        for di, det in enumerate(detections):
            if di in used_d:
                continue
            tracks.append(
                Track(next_track_id, det["cls_id"], det["conf"], det["box"], now, frame_ts)
            )
            next_track_id += 1


def compute_class_counts(snapshot):
    """
    Counts every confirmed track by class. Every class in your model is counted
    (healthy and all diseases, including custom ones).
    """
    counts = {}
    for tr in snapshot:
        if not tr.confirmed():
            continue
        name = class_name_of(tr.best_class())
        if name not in VALID_CLASSES:
            continue
        counts[name] = counts.get(name, 0) + 1
    return counts


# ======================================================================
# Supabase save - Live Stream Session
# ======================================================================
def _build_session_row():
    with tracks_lock:
        snapshot = list(tracks)
        raw_track_count = len(snapshot)

    confirmed = []
    for tr in snapshot:
        if not tr.confirmed():
            continue
        class_name = class_name_of(tr.best_class())
        if class_name not in VALID_CLASSES:
            continue
        confirmed.append((tr, class_name))

    if len(confirmed) < MIN_CONFIRMED_TO_SAVE:
        return None, len(confirmed), raw_track_count

    counts = {}
    confs = []
    for tr, class_name in confirmed:
        counts[class_name] = counts.get(class_name, 0) + 1
        confs.append(tr.best_confidence())

    with session_lock:
        start_ts = session_start_time
    duration = int(time.time() - start_ts) if start_ts else 0

    row = build_db_row(counts, sum(confs) / len(confs), duration)
    return row, len(confirmed), raw_track_count


def _capture_annotated_snapshot():
    """Returns a copy of the latest frame with bounding boxes & summary drawn."""
    snapshot_frame = None
    with frame_lock:
        if latest_frame is not None:
            snapshot_frame = latest_frame.copy()
        elif last_annotated_frame is not None:
            return last_annotated_frame.copy()

    if snapshot_frame is None:
        return None

    draw_tracks_and_summary(snapshot_frame)
    with frame_lock:
        globals()["last_annotated_frame"] = snapshot_frame.copy()
    return snapshot_frame


def save_session_to_supabase(force: bool = False):
    if supabase is None:
        print("[Supabase] Not configured, cannot save session.")
        return False

    row, n_confirmed, raw_count = _build_session_row()
    if row is None and not force:
        print(
            f"[Session] Skipping save: {n_confirmed} confirmed out of {raw_count} raw tracks."
        )
        return False

    if row is None and force:
        with session_lock:
            start_ts = session_start_time
        duration = int(time.time() - start_ts) if start_ts else 0
        row = build_db_row({}, 0.0, duration)

    snapshot_frame = _capture_annotated_snapshot()
    image_url = None

    if snapshot_frame is not None:
        try:
            success, encoded_img = cv2.imencode(
                ".jpg", snapshot_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
            )
            if success:
                file_bytes = encoded_img.tobytes()
                file_name = f"session_{int(time.time())}.jpg"

                supabase.storage.from_(SNAPSHOT_BUCKET).upload(
                    path=file_name,
                    file=file_bytes,
                    file_options={"content-type": "image/jpeg"},
                )
                image_url = supabase.storage.from_(SNAPSHOT_BUCKET).get_public_url(
                    file_name
                )
                print(f"[Supabase] Snapshot with bounding boxes uploaded: {image_url}")
        except Exception as e:
            print(f"[Supabase] Image upload failed: {type(e).__name__}: {e}")
    else:
        print("[Supabase] No frame available for bounding box snapshot.")

    row["image_url"] = image_url

    try:
        supabase.table(TABLE_LIVE).insert(row).execute()
        print(
            f"[Session] Saved to {TABLE_LIVE}: status={row['overall_health']} "
            f"healthy={row['healthy_count']} diseases={row['total_diseases_detected']} "
            f"image_url={bool(image_url)}"
        )
        return True
    except Exception as e:
        print(f"[Supabase] Session insert failed: {type(e).__name__}: {e}")
        return False


def _reset_session_tracks_locked():
    global tracks, next_track_id, session_start_time
    with tracks_lock:
        tracks = []
        next_track_id = 1
    session_start_time = None


# ======================================================================
# Session lifecycle & exit handlers
# ======================================================================
def _cancel_end_timer():
    global _end_timer
    with _end_timer_lock:
        if _end_timer is not None:
            _end_timer.cancel()
            _end_timer = None


def on_client_connected():
    """Called when the FIRST viewer connects.
    - If a session is already running (CCTV mode keeps it alive), the viewer joins it
      and sees the same totals.
    - Otherwise a brand-new session starts with every count at zero."""
    global session_active, session_saved, session_start_time

    with session_lock:
        resumable = session_active and not session_saved
    if resumable:
        _cancel_end_timer()
        print("[Session] Viewer joined a running session. Continuing totals.")
        return

    _cancel_end_timer()
    with session_lock:
        _reset_session_tracks_locked()      # sets session_start_time = None
        session_active = True
        session_saved = False
        session_start_time = time.time()    # set AFTER the reset
    print("[Session] New stream started. Total diseases reset to 0.")


def _finalize_session():
    """Saves and resets the session once nobody is watching (non-CCTV mode only)."""
    global session_active, session_saved, _end_timer
    with _end_timer_lock:
        _end_timer = None

    with clients_lock:
        if active_clients > 0:
            return

    with session_lock:
        if not session_active or session_saved:
            return
        session_saved = True
        session_active = False

    print("[Session] Saving session with bounding boxes to Supabase...")
    save_session_to_supabase(force=False)
    with session_lock:
        _reset_session_tracks_locked()
    print("[Session] Tracker reset. Ready for next session.")


def on_client_disconnected(last_client: bool):
    """A viewer leaving does NOT end the session in CCTV mode."""
    global _end_timer
    if not last_client:
        return

    if KEEP_STREAM_ALIVE:
        print("[Session] Last viewer left. Session keeps running (CCTV mode).")
        return

    # ---- Old behavior (KEEP_STREAM_ALIVE=0) ----
    with session_lock:
        if not session_active or session_saved:
            return

    _cancel_end_timer()

    if SESSION_GRACE_SECONDS <= 0:
        print("[Session] Last viewer left. Saving and resetting now.")
        threading.Thread(target=_finalize_session, daemon=True).start()
        return

    print(
        f"[Session] Last viewer left. Keeping totals for {SESSION_GRACE_SECONDS:.0f}s "
        f"before saving."
    )
    timer = threading.Timer(SESSION_GRACE_SECONDS, _finalize_session)
    timer.daemon = True
    with _end_timer_lock:
        _end_timer = timer
    timer.start()


def end_stream(reason: str = "user"):
    """Explicit 'End streaming': closes every open /video_feed, saves the session
    to Supabase and resets the totals. Returns True if a session was saved."""
    global session_active, session_saved, stream_epoch
    _cancel_end_timer()
    stream_epoch += 1                      # tells every open /video_feed to close
    with session_lock:
        if not session_active or session_saved:
            return False
        session_saved = True
        session_active = False
    print(f"[Session] Stream ended by {reason}. Saving...")
    save_session_to_supabase(force=False)
    with session_lock:
        _reset_session_tracks_locked()
    print("[Session] Tracker reset. Ready for next session.")
    return True


def flush_active_session_on_exit(reason: str = "exit"):
    """Ensures any active or unsaved tracked detections are saved when app exits."""
    global session_active, session_saved, _shutting_down
    _cancel_end_timer()
    with session_lock:
        if _shutting_down and session_saved:
            return
        _shutting_down = True
        with tracks_lock:
            has_tracks = len(tracks) > 0
        if not session_active and not has_tracks:
            return
        session_active = False
        session_saved = True

    print(f"[Session] Application {reason} detected. Saving session to Supabase...")
    save_session_to_supabase(force=False)
    with session_lock:
        _reset_session_tracks_locked()


def _handle_signal(signum, _frame):
    flush_active_session_on_exit(reason=f"signal {signum}")
    raise SystemExit(0)


atexit.register(flush_active_session_on_exit, "atexit")
for _sig in (signal.SIGTERM, signal.SIGINT):
    try:
        signal.signal(_sig, _handle_signal)
    except Exception:
        pass


def session_flush_thread():
    global session_start_time
    while True:
        time.sleep(SESSION_FLUSH_INTERVAL)
        if not ENABLE_PERIODIC_FLUSH:
            continue
        with session_lock:
            if not session_active:
                continue
            saved = save_session_to_supabase(force=False)
            if saved:
                _reset_session_tracks_locked()
                session_start_time = time.time()
                print("[Session] Periodic flush complete. Window restarted.")


# ======================================================================
# Reader thread (Optional LAN stream reader; use /push_frame over internet)
# ======================================================================
def reader_thread():
    global latest_frame, frame_id, last_frame_push_time, latest_frame_ts
    session = requests.Session()
    backoff = 1

    while True:
        try:
            print(f"[Reader] Connecting to {ESP32_CAM_URL}")
            resp = session.get(
                ESP32_CAM_URL,
                stream=True,
                timeout=(3, 5),
                headers={"Cache-Control": "no-cache"},
            )
            resp.raise_for_status()
            print("[Reader] Connected.")
            backoff = 1
            buf = bytearray()

            for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                if not chunk:
                    continue
                buf.extend(chunk)

                last_jpg = None
                while True:
                    a = buf.find(b"\xff\xd8")
                    if a == -1:
                        buf.clear()
                        break
                    b = buf.find(b"\xff\xd9", a + 2)
                    if b == -1:
                        if a > 0:
                            del buf[:a]
                        break
                    last_jpg = bytes(buf[a : b + 2])
                    del buf[: b + 2]

                if len(buf) > 4_000_000:
                    buf.clear()

                if last_jpg is not None:
                    frame = cv2.imdecode(
                        np.frombuffer(last_jpg, np.uint8), cv2.IMREAD_COLOR
                    )
                    if frame is not None:
                        with frame_lock:
                            latest_frame = frame
                            frame_id += 1
                            last_frame_push_time = time.time()
                            latest_frame_ts = last_frame_push_time

        except Exception as e:
            print(f"[Reader] Connection dropped: {e}. Reconnecting in {backoff}s...")
            time.sleep(backoff)
            backoff = min(backoff * 2, 10)


# ======================================================================
# Detection + inference thread
# ======================================================================
def extract_box(det):
    try:
        if hasattr(det, "xyxyxyxy") and det.xyxyxyxy is not None:
            pts = det.xyxyxyxy[0].cpu().numpy()
            return (
                int(np.min(pts[:, 0])),
                int(np.min(pts[:, 1])),
                int(np.max(pts[:, 0])),
                int(np.max(pts[:, 1])),
            )
        if hasattr(det, "xyxy") and det.xyxy is not None:
            x1, y1, x2, y2 = map(int, det.xyxy[0])
            return (x1, y1, x2, y2)
    except Exception:
        pass
    return None


def _store_debug(frame, rows, kept):
    """Saves the latest raw detections for /api/debug and prints them 1x/second."""
    global _last_debug_print
    with debug_lock:
        debug_info["time"] = datetime.now().isoformat(timespec="seconds")
        debug_info["frame_shape"] = list(frame.shape)
        debug_info["raw_count"] = len(rows)
        debug_info["kept_count"] = kept
        debug_info["detections"] = rows

    now = time.time()
    if DEBUG_DETECT and now - _last_debug_print >= 1.0:
        _last_debug_print = now
        print(f"[DEBUG] frame={frame.shape} raw={len(rows)} kept={kept}")
        for r in rows:
            print(f"[DEBUG]   '{r['raw_name']}' -> '{r['name']}' "
                  f"conf={r['conf']} => {r['result']}")


def detect_lettuce(frame):
    """Runs the model and returns the detections that pass the filter.
    Used by both the live stream and /upload so they behave identically.
    Never raises on bad input: returns [] instead."""
    if not is_valid_frame(frame):
        return []
    if not frame_has_plant_scene(frame):
        return []

    with model_lock:
        results = model.predict(
            source=frame,
            conf=CONF_THRESHOLD,
            imgsz=INFER_IMGSZ,
            verbose=False,
            agnostic_nms=AGNOSTIC_NMS,
            max_det=30,
        )
    r0 = results[0]

    if r0.boxes is not None and len(r0.boxes) > 0:
        dets = list(r0.boxes)
    elif hasattr(r0, "obb") and r0.obb is not None and len(r0.obb) > 0:
        dets = list(r0.obb)
    else:
        dets = []

    clean, rows = [], []
    for det in dets:
        cls_id = int(det.cls[0])
        raw_name = model.names.get(cls_id, "?")
        cls_name = normalize_name(raw_name)
        conf = float(det.conf[0]) if det.conf is not None else 0.0
        box = extract_box(det)

        if box is None:
            rows.append({"raw_name": raw_name, "name": cls_name, "conf": round(conf, 3),
                         "box": None, "result": "no box"})
            continue

        ok, reason = validate_lettuce_detection(frame, box, conf, cls_name)
        rows.append({"raw_name": raw_name, "name": cls_name, "conf": round(conf, 3),
                     "box": list(box), "result": "kept" if ok else reason})
        if not ok:
            _log_reject(reason)
            continue

        # Disease label on a box with no lesion colors -> it is really healthy lettuce.
        if DISEASE_COLOR_CHECK and cls_name in LESION_CHECK_CLASSES:
            lr = lesion_ratio(frame, box)
            if lr is not None and lr < MIN_LESION_RATIO:
                if HEALTHY_CLS_ID is None:
                    rows[-1]["result"] = f"dropped: no lesion color ({lr:.3f})"
                    continue
                rows[-1]["name"] = "healthy"
                rows[-1]["result"] = (
                    f"kept (relabelled {cls_name} -> healthy: lesion color {lr:.3f} "
                    f"< {MIN_LESION_RATIO:.2f})"
                )
                cls_id, cls_name = HEALTHY_CLS_ID, "healthy"

        clean.append({"cls_id": cls_id, "name": cls_name, "conf": conf, "box": box})

    clean = dedupe_detections(resolve_healthy_vs_disease(clean))
    survivors = {tuple(d["box"]) for d in clean}
    for r in rows:
        if r["result"].startswith("kept") and r["box"] is not None and tuple(r["box"]) not in survivors:
            r["result"] = "dropped: lost healthy-vs-disease margin or overlap"
    _store_debug(frame, rows, len(clean))
    return clean


def inference_thread():
    last_infer = 0.0
    last_seen_frame = -1
    last_annotated_at = 0.0
    consecutive_errors = 0
    while True:
        now = time.time()
        if now - last_infer < INFER_INTERVAL:
            time.sleep(0.01)
            continue

        frame = None
        fid = -1
        frame_ts = 0.0
        with frame_lock:
            if latest_frame is not None:
                fid = frame_id
                frame = latest_frame  # no copy needed: inference never modifies it
                frame_ts = latest_frame_ts

        if frame is None or fid == last_seen_frame:
            time.sleep(0.005)
            continue

        last_seen_frame = fid
        last_infer = now

        try:
            clean = detect_lettuce(frame)
            consecutive_errors = 0

            # Only track while a livestream session is active. In CCTV mode the
            # session stays active until you end the stream or the app exits.
            with session_lock:
                active = session_active
            if active:
                tracker_update(clean, time.time(), frame_ts)

                # Cache an annotated frame only occasionally (saves CPU = less lag)
                if clean and (now - last_annotated_at) >= ANNOTATED_SNAPSHOT_EVERY:
                    annotated = frame.copy()
                    draw_tracks_and_summary(annotated)
                    with frame_lock:
                        globals()["last_annotated_frame"] = annotated
                    last_annotated_at = time.time()

        except Exception as e:
            consecutive_errors += 1
            print(f"[Infer] {type(e).__name__}: {e} (error #{consecutive_errors})")
            time.sleep(min(0.2 * consecutive_errors, 3.0))  # back off instead of spinning


# ======================================================================
# Drawing & Total Diseases Screen Overlay
# ======================================================================
def draw_tracks_and_summary(frame):
    now = time.time()
    with tracks_lock:
        snapshot = list(tracks)

    # 1. Draw bounding boxes: smooth glide, fade in/out, readable labels
    fh, fw = frame.shape[:2]
    for tr in snapshot:
        age = now - tr.last_seen
        if age > MEMORY_TIME:
            continue
        if not tr.confirmed():
            continue
        cls_id = tr.best_class()
        name = class_name_of(cls_id)

        # fade in when new, fade out as the memory expires
        fade_in = min(1.0, (now - tr.first_seen) / FADE_IN_SECONDS)
        remaining = MEMORY_TIME - age
        fade_out = 1.0 if remaining >= FADE_OUT_SECONDS else max(0.0, remaining / FADE_OUT_SECONDS)
        alpha = min(fade_in, fade_out)
        if alpha < 0.08:
            continue

        x1, y1, x2, y2 = tr.current_box(now)
        x1 = max(0, min(x1, fw - 1))
        x2 = max(0, min(x2, fw - 1))
        y1 = max(0, min(y1, fh - 1))
        y2 = max(0, min(y2, fh - 1))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue

        base = get_class_color(name)
        color = tuple(int(c * alpha) for c in base)
        thickness = 3 if age <= STALE_AFTER else 2  # thinner = remembered, not live

        label = f"#{tr.track_id} {name.title()} {tr.smooth_conf * 100:.0f}%"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
        )
        ly2 = y1 if y1 - th - baseline - 6 >= 0 else y1 + th + baseline + 6
        ly1 = ly2 - th - baseline - 6
        lx2 = min(fw - 1, x1 + tw + 8)
        cv2.rectangle(frame, (x1, ly1), (lx2, ly2), color, -1)
        cv2.putText(
            frame,
            label,
            (x1 + 4, ly2 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # 2. Summary counts: every confirmed track, regardless of age or frame content.
    counts = compute_class_counts(snapshot)
    _, _, _, _, _, diseased_total = split_counts(counts)

    # 3. Draw summary bar with total diseases, positioned at Y=80
    summary_text = f"Total diseases: {diseased_total}"

    cv2.putText(
        frame, summary_text, (12, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        summary_text,
        (10, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


# ======================================================================
# Stream generator (CCTV style: never ends because of a camera gap)
# ======================================================================
active_clients = 0
clients_lock = threading.Lock()


def _placeholder(text):
    img = np.zeros((480, 640, 3), np.uint8)
    cv2.putText(img, text, (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    return img


def generate_frames():
    global active_clients

    with clients_lock:
        active_clients += 1
        is_first = active_clients == 1
    if is_first:
        on_client_connected()
    else:
        _cancel_end_timer()
    print(f"[Stream] Client connected. Active: {active_clients}")

    my_epoch = stream_epoch
    last_yielded = -1
    last_sent_at = 0.0
    last_good = None  # last annotated frame, resent when the camera goes quiet

    try:
        while stream_epoch == my_epoch:      # ends only on end_stream() / client disconnect
            now = time.time()
            frame, fid = None, last_yielded
            with frame_lock:
                if latest_frame is not None and frame_id != last_yielded:
                    fid = frame_id
                    frame = latest_frame.copy()

            if frame is not None:
                draw_tracks_and_summary(frame)
                last_good = frame
                last_yielded = fid
            else:
                if now - last_sent_at < KEEPALIVE_INTERVAL:
                    time.sleep(0.02)
                    continue
                # Camera is silent: keep the connection open with the last frame
                if last_good is not None:
                    frame = last_good.copy()
                    if not is_camera_online():
                        cv2.putText(frame, "CAMERA OFFLINE - reconnecting...", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
                else:
                    frame = _placeholder("Waiting for camera...")

            ok, buffer = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
            )
            if not ok:
                time.sleep(0.02)
                continue

            last_sent_at = time.time()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )

    except GeneratorExit:
        print("[Stream] Client closed connection.")
    except Exception as e:
        print(f"[Stream] Client stream error ({type(e).__name__}): {e}")
    finally:
        with clients_lock:
            active_clients = max(0, active_clients - 1)
            was_last = active_clients == 0
        print(f"[Stream] Client disconnected. Active: {active_clients}")

        if was_last:
            on_client_disconnected(last_client=True)


# ======================================================================
# Scheduled-scan analysis (For Notifications / Periodic Scans)
# ======================================================================
def analyze_image(frame):
    dets = detect_lettuce(frame)
    counts, confs = {}, []
    for d in dets:
        print(f"[Analyze] Accepted: class={d['name']} conf={d['conf']:.3f}")
        if d["name"] in VALID_CLASSES:
            counts[d["name"]] = counts.get(d["name"], 0) + 1
            confs.append(d["conf"])

    avg_conf = sum(confs) / len(confs) if confs else 0.0
    return counts, avg_conf, dets


def save_scan_to_supabase(counts, avg_conf):
    """Returns the result row (also sent back to the app)."""
    healthy, powdery, downy, bacterial, other, diseased = split_counts(counts)
    total = healthy + diseased

    db_row = build_db_row(counts, avg_conf)

    # What the app receives: the DB row plus a full per-class breakdown.
    result = dict(db_row)
    result["other_disease_count"] = other
    result["class_counts"] = dict(counts)

    if supabase is None:
        print("[Supabase] Not configured, scan not saved.")
        return result

    if total == 0:
        print("[Scan] No confident detection, nothing saved.")
        return result

    try:
        supabase.table(TABLE_SCAN).insert(db_row).execute()
        print(
            f"[Scan] Saved to {TABLE_SCAN}: {db_row['overall_health']} | "
            f"healthy={healthy} diseased={diseased}"
        )
    except Exception as e:
        print(f"[Supabase] Scan insert failed: {type(e).__name__}: {e}")
    return result


def push_notification(row):
    global notif_counter
    healthy = row["healthy_count"]
    diseased = row["total_diseases_detected"]
    total = healthy + diseased

    if total == 0:
        title, msg = "Lettuce scan", "No confident detection in the latest capture."
    elif diseased == 0:
        title = "All lettuce healthy"
        msg = f"{total} plant(s) scanned, all healthy."
    else:
        parts = []
        for name, count in (row.get("class_counts") or {}).items():
            if name != "healthy" and count:
                parts.append(f"{count} {name}")
        title = f"{diseased} diseased lettuce detected"
        msg = (
            f"{healthy} healthy, {diseased} diseased ({', '.join(parts)}). "
            f"Status: {row['overall_health']}"
        )

    with notif_lock:
        notif_counter += 1
        notifications.append({
            "id": notif_counter,
            "title": title,
            "message": msg,
            "healthy": healthy,
            "diseased": diseased,
            "time": datetime.now().isoformat(timespec="seconds"),
        })
        _save_notif_counter()
        print(f"[Notify] #{notif_counter} queued: {title}")


# ======================================================================
# Routes
# ======================================================================
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Lettuce Disease Detection</title>
    <style>
        body { text-align: center; font-family: Arial, sans-serif; background: #121212; color: #ffffff; }
        h1 { margin-top: 30px; }
        img { border: 4px solid #444; border-radius: 8px; margin-top: 20px; max-width: 95%; }
        button { margin-top: 16px; padding: 10px 20px; font-size: 16px; border: 0;
                 border-radius: 6px; background: #c62828; color: #fff; cursor: pointer; }
    </style>
</head>
<body>
    <h1>ESP32-CAM Lettuce Detection</h1>
    <img src="/video_feed" alt="YOLO Video Stream">
    <br>
    <button onclick="fetch('/session/end', {method: 'POST'}).then(() => alert('Streaming ended and session saved.'))">
        End streaming
    </button>
</body>
</html>
"""


@app.errorhandler(HTTPException)
def handle_http_exception(e):
    """404, 405, 413 (file too large), etc. are returned as clean JSON."""
    return jsonify({"error": e.name, "message": e.description}), e.code


@app.errorhandler(Exception)
def handle_unexpected_exception(e):
    """Any unhandled error: log it, return JSON, never crash the server."""
    print(f"[Error] Unhandled {type(e).__name__}: {e}")
    return jsonify({
        "error": "Internal server error",
        "message": "Something went wrong while processing the request.",
    }), 500


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/push_frame", methods=["POST"])
def push_frame():
    """Receives live JPEG frames pushed over the internet by the ESP32-CAM."""
    global latest_frame, frame_id, last_frame_push_time, pushed_frames_count, latest_frame_ts

    if CAM_PUSH_TOKEN:
        token = request.headers.get("X-Cam-Token", "")
        if token != CAM_PUSH_TOKEN:
            return jsonify({"error": "unauthorized"}), 401

    data = request.get_data()
    if not data:
        return jsonify({"error": "empty body"}), 400

    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if not is_valid_frame(frame):
        return jsonify({"error": "bad or too small image"}), 400

    with frame_lock:
        latest_frame = frame
        frame_id += 1
        last_frame_push_time = time.time()
        latest_frame_ts = last_frame_push_time
        pushed_frames_count += 1
        count = pushed_frames_count

    if count % 50 == 1:
        print(f"[Push] Received frame #{count} ({frame.shape[1]}x{frame.shape[0]})")

    return jsonify({"ok": True, "frame_id": frame_id})


@app.route("/cam_status")
def cam_status():
    with frame_lock:
        last_push = last_frame_push_time
        total_pushed = pushed_frames_count
    age = round(time.time() - last_push, 2) if last_push > 0 else None
    return jsonify({
        "online": is_camera_online(),
        "last_push_age_seconds": age,
        "total_frames_pushed": total_pushed,
    })


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/session/end", methods=["POST"])
@app.route("/stream/stop", methods=["POST"])
def end_session_route():
    """'End streaming' button: closes every open stream, saves and resets the session."""
    return jsonify({"ended": end_stream("user")})


@app.route("/session/status")
def session_status():
    """Lets the app show whether a stream/session is running."""
    with session_lock:
        active = session_active
        start = session_start_time
    with tracks_lock:
        snapshot = list(tracks)
    _, _, _, _, _, diseased = split_counts(compute_class_counts(snapshot))
    with clients_lock:
        viewers = active_clients
    return jsonify({
        "session_active": active,
        "keep_stream_alive": KEEP_STREAM_ALIVE,
        "viewers": viewers,
        "camera_online": is_camera_online(),
        "duration_seconds": int(time.time() - start) if start else 0,
        "total_diseases": diseased,
    })


@app.route("/upload", methods=["POST"])
def upload():
    data = request.get_data()
    if not data:
        return jsonify({"error": "empty body"}), 400

    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if not is_valid_frame(frame):
        return jsonify({"error": "Invalid image: file is corrupt, empty, or too small."}), 400

    try:
        counts, avg_conf, dets = analyze_image(frame)
        detections = [
            {"class": d["name"], "conf": round(d["conf"], 3), "box": list(d["box"])}
            for d in dets
        ]

        total = sum(counts.values())
        if total == 0:
            print(f"[Upload] No confident detection. detections={detections}")
            return jsonify({
                "ok": True,
                "classified": False,
                "note": "No confident detection in this image.",
                "detections": detections,
                "result": None,
            })

        row = save_scan_to_supabase(counts, avg_conf)
        push_notification(row)
        print(f"[Upload] Scan done: {counts} avg_conf={avg_conf:.3f}")
        return jsonify({
            "ok": True,
            "classified": True,
            "detections": detections,
            "result": row,
        })
    except Exception as e:
        print(f"[Upload] {type(e).__name__}: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/debug")
def debug_api():
    """Last raw detections and why each was kept or rejected. Open this in a browser."""
    with debug_lock:
        return jsonify({
            **debug_info,
            "model_file": MODEL_INFO,
            "settings": {
                "strict_filter": STRICT_FILTER,
                "conf_threshold": CONF_THRESHOLD,
                "min_conf_healthy": MIN_CONF_HEALTHY,
                "min_conf_disease": MIN_CONF_DISEASE,
                "min_frames_to_confirm": MIN_FRAMES_TO_CONFIRM,
                "disease_margin": DISEASE_MARGIN,
                "same_object_iou": SAME_OBJECT_IOU,
                "disease_color_check": DISEASE_COLOR_CHECK,
                "min_lesion_ratio": MIN_LESION_RATIO,
                "agnostic_nms": AGNOSTIC_NMS,
                "imgsz": INFER_IMGSZ,
                "keep_stream_alive": KEEP_STREAM_ALIVE,
                "cam_online_timeout": CAM_ONLINE_TIMEOUT,
            },
            "model_names": {str(k): v for k, v in model.names.items()},
            "normalized_names": {str(k): v for k, v in _mapped.items()},
            "counted_classes": sorted(VALID_CLASSES),
            "disease_classes": sorted(DISEASE_CLASSES),
        })


@app.route("/api/notifications")
@app.route("/notifications")
def notifications_api():
    try:
        since = int(request.args.get("since", -1))
    except ValueError:
        since = -1

    with notif_lock:
        latest = notif_counter
        if since < 0:
            items = [notifications[-1]] if notifications else []
        else:
            items = [n for n in notifications if n["id"] > since]

    return jsonify({"latest_id": latest, "items": items})


@app.route("/api/counts")
@app.route("/counts")
def counts_api():
    with tracks_lock:
        snapshot = list(tracks)

    per_class = compute_class_counts(snapshot)

    total = sum(per_class.values())
    healthy = per_class.get("healthy", 0)
    diseased = total - healthy

    return jsonify({
        "camera_online": is_camera_online(),
        "per_class": per_class,
        "total_unique_plants": total,
        "healthy": healthy,
        "diseased": diseased,
        "total_diseases": diseased,  # same number shown on the video overlay
    })


@app.route("/api/history")
@app.route("/history")
def history():
    if supabase is None:
        return jsonify({"error": "supabase not configured"})

    source = request.args.get("source", "live").lower()
    table = {"live": TABLE_LIVE, "scan": TABLE_SCAN}.get(source)
    if table is None:
        return jsonify({"error": "source must be 'live' or 'scan'"}), 400

    try:
        limit = int(request.args.get("limit", 50))
        res = (
            supabase.table(table)
            .select("*")
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return jsonify({"source": source, "records": res.data or []})
    except Exception as e:
        return jsonify({"error": str(e)})


@app.route("/snapshot")
def snapshot():
    """Returns the newest raw camera frame (no boxes) as a JPEG.
    Use it to collect training photos from the ESP32-CAM: open /snapshot and save the image."""
    with frame_lock:
        frame = latest_frame.copy() if latest_frame is not None else None
    if frame is None:
        return jsonify({"error": "no frame yet"}), 404
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        return jsonify({"error": "encode failed"}), 500
    return Response(buf.tobytes(), mimetype="image/jpeg")


@app.route("/health")
def health():
    with session_lock:
        active = session_active
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "model_file": MODEL_INFO,
        "camera_online": is_camera_online(),
        "session_active": active,
    })


@app.route("/session/force_save", methods=["POST"])
def force_save_session():
    force = request.args.get("force", "0") == "1"
    ok = save_session_to_supabase(force=force)
    return jsonify({"saved": ok})


# Start background threads once when module loads
_bg_threads_started = False
_bg_threads_lock = threading.Lock()


def ensure_background_threads():
    global _bg_threads_started
    with _bg_threads_lock:
        if not _bg_threads_started:
            threading.Thread(target=inference_thread, daemon=True).start()
            threading.Thread(target=session_flush_thread, daemon=True).start()
            _bg_threads_started = True


ensure_background_threads()

# ======================================================================
# Main
# ======================================================================
if __name__ == "__main__":
    ensure_background_threads()
    if ENABLE_LAN_READER:
        threading.Thread(target=reader_thread, daemon=True).start()
    port = int(os.environ.get("PORT", 5000))
    print(f"[Main] Background threads started. Serving on http://0.0.0.0:{port}")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
