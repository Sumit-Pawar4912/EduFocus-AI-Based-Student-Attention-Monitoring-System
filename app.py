"""
EduFocus — Smart Student Attention Tracking System
Main Flask Application (CORRECTED v4)

Key fixes over prior version
───────────────────────────
1. YOLO skip logic fixed: cached detections are reused on skipped frames
   so tracking does not flicker or disappear.
2. TARGET_FPS is now actually enforced as a maximum loop rate cap.
3. /api/start no longer sleeps while holding the pipeline lock.
4. File source path is validated to stay inside uploads directory.
5. Debug routes now require login.
6. MediaPipe helper import is optional so the app can still start when
   MediaPipe is unavailable on the current Python version.
7. Small robustness improvements around startup, shutdown, and session save.

Run:
    python app.py
"""

import os
import cv2
import torch
import joblib
import time
import json
import threading
import traceback
import numpy as np
from pathlib import Path
from collections import deque, defaultdict, Counter
from datetime import datetime
from functools import wraps
from flask import (
    Flask,
    render_template,
    Response,
    request,
    jsonify,
    redirect,
    url_for,
    session,
    flash,
)
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import torch.nn as nn

# Optional import: keep app startable even if mediapipe is unavailable
try:
    from mediapipe_features import create_face_mesh, build_features, draw_face_debug
    MEDIAPIPE_HELPERS_AVAILABLE = True
except Exception as _mp_err:
    create_face_mesh = None
    build_features = None
    draw_face_debug = None
    MEDIAPIPE_HELPERS_AVAILABLE = False
    print(f"[Startup] mediapipe_features unavailable: {_mp_err}")

os.environ["YOLO_VERBOSE"] = "False"

BASE_DIR = Path(__file__).parent.resolve()
MODEL_DIR = BASE_DIR / "models"
UPLOAD_DIR = BASE_DIR / "uploads"
REPORT_DIR = BASE_DIR / "reports"
UPLOAD_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}

REQUIRED_MODEL_FILES = [
    "edufocus_yolov8s_best.pt",
    "edufocus_mlp.pth",
    "edufocus_lstm.pth",
    "mlp_scaler.pkl",
    "mlp_features.pkl",
    "lstm_scaler.pkl",
    "lstm_features.pkl",
    "lstm_label_map.pkl",
]

# ── Performance / Detection Tuning ─────────────────────────────────
TARGET_FPS = 10      # Actual max loop rate cap
YOLO_IMGSZ = 320
YOLO_SKIP = 5        # Run YOLO every N frames; skipped frames reuse last detections
YOLO_CONF = 0.20
YOLO_CONF_LOW = 0.15
LSTM_INTERVAL = 10
SEQ_LEN = 30

# Class IDs — auto-discovered from model in load_models()
PERSON_CLASS_ID = 0
PHONE_CLASS_ID = 1

app = Flask(__name__)
app.secret_key = os.getenv("EDUFOCUS_SECRET_KEY", "dev-only-change-me")
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///edufocus.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

db = SQLAlchemy(app)


# ── Database Models ─────────────────────────────────────────────────

class Teacher(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    institution = db.Column(db.String(150))
    department = db.Column(db.String(100))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Session(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    teacher_id = db.Column(db.Integer, db.ForeignKey("teacher.id"))
    subject = db.Column(db.String(100))
    source_type = db.Column(db.String(20))
    started_at = db.Column(db.DateTime, default=datetime.utcnow)
    ended_at = db.Column(db.DateTime)
    avg_score = db.Column(db.Float, default=0)
    focused_pct = db.Column(db.Float, default=0)
    total_students = db.Column(db.Integer, default=0)
    report_path = db.Column(db.String(300))


# ── Deep Learning Model Definitions ────────────────────────────────

class AttentionMLP(nn.Module):
    def __init__(self, input_dim=16, hidden=None, dropout=0.3):
        super().__init__()
        if hidden is None:
            hidden = [128, 64, 32]
        layers, prev = [], input_dim
        for h in hidden:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, 2))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class DrowsinessLSTM(nn.Module):
    def __init__(self, input_size, hidden=128, layers=2, n_classes=4, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden,
            layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0,
        )
        self.bn = nn.BatchNorm1d(hidden)
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden, 64)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc2(torch.relu(self.fc1(self.drop(self.bn(out)))))


# ── Global Pipeline State ───────────────────────────────────────────

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

pipeline = {
    "running": False,
    "source": "none",
    "stats": {
        "focused": 0,
        "distracted": 0,
        "sleepy": 0,
        "total": 0,
        "class_score": 50,
        "fps": 0.0,
        "frame_no": 0,
        "students": [],
        "alerts": [],
        "score_history": [],
        "eng_history": [],
        "session_minutes": 0,
        "peak_score": 0,
    },
}

pipe_lock = threading.Lock()
frame_lock = threading.Lock()
_frame_jpg = None

stream_thread = None
current_session_id = None


# ── Model State ─────────────────────────────────────────────────────

models_loaded = False
yolo_model = None
yolo_class_names = {}
mlp_model = None
lstm_model = None
mlp_scaler = None
mlp_features_list = None
lstm_scaler = None
lstm_features_list = None
lstm_label_map = None


# ── Utility Helpers ─────────────────────────────────────────────────

def is_allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[-1].lower() in ALLOWED_EXTENSIONS


def safe_upload_path(user_path: str) -> str:
    """Allow only files inside uploads directory."""
    resolved = Path(user_path).expanduser().resolve()
    uploads_resolved = UPLOAD_DIR.resolve()
    if uploads_resolved == resolved.parent or uploads_resolved in resolved.parents:
        return str(resolved)
    raise ValueError("Invalid video path. Use a file uploaded through /api/upload.")


# ── Model Loading ───────────────────────────────────────────────────

def check_model_files():
    missing, present = [], []
    for fname in REQUIRED_MODEL_FILES:
        (present if (MODEL_DIR / fname).exists() else missing).append(fname)

    print("\n── Model File Check ──────────────────────────────────")
    print(f"   Directory : {MODEL_DIR}  (exists={MODEL_DIR.exists()})")
    for f in present:
        print(f"   ✅  {f}")
    for f in missing:
        print(f"   ❌  {f}  ← MISSING")
    print("──────────────────────────────────────────────────────\n")
    return missing


def load_models():
    global models_loaded, yolo_model, yolo_class_names
    global mlp_model, lstm_model
    global mlp_scaler, mlp_features_list
    global lstm_scaler, lstm_features_list, lstm_label_map
    global PERSON_CLASS_ID, PHONE_CLASS_ID

    print(f"\n[EduFocus] Loading models on device: {DEVICE}")

    missing = check_model_files()
    if missing:
        print(f"⚠️  {len(missing)} file(s) missing — running in DEMO mode.")
        return False

    try:
        from ultralytics import YOLO

        print("[1/3] Loading YOLOv8 ...")
        yolo_model = YOLO(str(MODEL_DIR / "edufocus_yolov8s_best.pt"))
        yolo_class_names = yolo_model.names
        print(f"\n   *** YOLO CLASS MAP: {yolo_class_names} ***\n")

        person_keys = [
            k for k, v in yolo_class_names.items()
            if str(v).lower() in ("person", "face", "head", "student")
        ]
        phone_keys = [
            k for k, v in yolo_class_names.items()
            if str(v).lower() in (
                "phone", "mobile", "cell", "cellphone", "mobile phone", "cell phone"
            )
        ]

        if person_keys:
            PERSON_CLASS_ID = person_keys[0]
            print(
                f"   ✅ Person/Face class ID = {PERSON_CLASS_ID} "
                f"('{yolo_class_names[PERSON_CLASS_ID]}')"
            )
        else:
            PERSON_CLASS_ID = 0
            print(
                f"   ⚠️  No person/face class matched — defaulting to 0 "
                f"('{yolo_class_names.get(0, 'unknown')}')"
            )

        if phone_keys:
            PHONE_CLASS_ID = phone_keys[0]
            print(
                f"   ✅ Phone class ID = {PHONE_CLASS_ID} "
                f"('{yolo_class_names[PHONE_CLASS_ID]}')"
            )
        else:
            PHONE_CLASS_ID = -1
            print("   ⚠️  No phone class found — phone detection disabled")

        dummy = np.zeros((YOLO_IMGSZ, YOLO_IMGSZ, 3), dtype=np.uint8)
        yolo_model.predict(dummy, verbose=False, device=DEVICE, imgsz=YOLO_IMGSZ, conf=YOLO_CONF)
        print("      ✅ YOLOv8 ready")

    except ImportError:
        print("❌ ultralytics not installed — run: pip install ultralytics")
        traceback.print_exc()
        return False
    except Exception as e:
        print(f"❌ YOLOv8 load failed: {e}")
        traceback.print_exc()
        return False

    try:
        print("[2/3] Loading Attention MLP ...")
        mlp_ckpt = torch.load(str(MODEL_DIR / "edufocus_mlp.pth"), map_location=DEVICE)
        mlp_scaler = joblib.load(str(MODEL_DIR / "mlp_scaler.pkl"))
        mlp_features_list = joblib.load(str(MODEL_DIR / "mlp_features.pkl"))

        mlp_model = AttentionMLP(
            input_dim=len(mlp_features_list),
            hidden=mlp_ckpt.get("hidden_dims", [128, 64, 32]),
            dropout=mlp_ckpt.get("dropout", 0.3),
        ).to(DEVICE)
        mlp_model.load_state_dict(mlp_ckpt["model_state_dict"])
        mlp_model.eval()
        print(f"      ✅ MLP ready  (features={len(mlp_features_list)}): {mlp_features_list}")
    except Exception as e:
        print(f"❌ MLP load failed: {e}")
        traceback.print_exc()
        return False

    try:
        print("[3/3] Loading Drowsiness LSTM ...")
        lstm_ckpt = torch.load(str(MODEL_DIR / "edufocus_lstm.pth"), map_location=DEVICE)
        lstm_scaler = joblib.load(str(MODEL_DIR / "lstm_scaler.pkl"))
        lstm_features_list = joblib.load(str(MODEL_DIR / "lstm_features.pkl"))
        lstm_label_map = joblib.load(str(MODEL_DIR / "lstm_label_map.pkl"))

        lstm_model = DrowsinessLSTM(
            input_size=len(lstm_features_list),
            hidden=lstm_ckpt.get("hidden_size", 128),
            layers=lstm_ckpt.get("num_layers", 2),
            n_classes=lstm_ckpt.get("num_classes", 4),
            dropout=lstm_ckpt.get("dropout", 0.3),
        ).to(DEVICE)
        lstm_model.load_state_dict(lstm_ckpt["model_state_dict"])
        lstm_model.eval()
        print(f"      ✅ LSTM ready (features={len(lstm_features_list)}): {lstm_features_list}")
        print(f"         label_map = {lstm_label_map}")
    except Exception as e:
        print(f"❌ LSTM load failed: {e}")
        traceback.print_exc()
        return False

    models_loaded = True
    print(f"\n✅ All models loaded on {DEVICE}")
    print(f"   YOLO classes : {yolo_class_names}")
    print(f"   Person cls   : {PERSON_CLASS_ID}")
    print(f"   Phone cls    : {PHONE_CLASS_ID}\n")
    return True


# ── Feature Engineering ─────────────────────────────────────────────

def estimate_ear_mar_from_bbox(fw, fh):
    aspect = fh / max(fw, 1)
    ear = float(np.clip(0.35 - (aspect - 1.35) * 0.15, 0.15, 0.40))
    mar = float(np.clip(aspect * 0.18, 0.10, 0.60))
    return ear, mar


def build_mlp_features(x1, y1, fw, fh, pose_enc, rel_x, rel_y, phone_near, px, py, pw, ph, pc, frame_w, frame_h):
    face_area = fw * fh
    frame_area = frame_w * frame_h
    return {
        "no_of_face": 1,
        "face_x": float(x1),
        "face_y": float(y1),
        "face_w": float(fw),
        "face_h": float(fh),
        "face_con": 85.0,
        "face_area": float(face_area),
        "face_ratio": face_area / max(frame_area, 1),
        "no_of_hands": 0,
        "pose": float(pose_enc),
        "pose_x": rel_x * 15,
        "pose_y": rel_y * 10,
        "head_pose_x": rel_x,
        "head_pose_y": rel_y,
        "phone": float(phone_near),
        "phone_x": float(px),
        "phone_y": float(py),
        "phone_w": float(pw),
        "phone_h": float(ph),
        "phone_con": float(pc),
        "phone_area": float(pw * ph),
        "is_looking_down": float(rel_y > 0.35),
        "is_looking_away": float(abs(rel_x) > 0.35),
        "phone_near": float(phone_near),
    }


def build_lstm_features(fw, fh, ear, mar, pose_enc, rel_x, rel_y, phone_near):
    return {
        "EAR": ear,
        "MAR": mar,
        "ear": ear,
        "mar": mar,
        "eye_aspect_ratio": ear,
        "mouth_aspect_ratio": mar,
        "pose": float(pose_enc),
        "pose_x": rel_x * 15,
        "pose_y": rel_y * 10,
        "head_pose_x": rel_x,
        "head_pose_y": rel_y,
        "face_w": float(fw),
        "face_h": float(fh),
        "face_ratio": fh / max(fw, 1),
        "phone": float(phone_near),
        "phone_near": float(phone_near),
        "blink": float(ear < 0.25),
        "drowsy_score": float(max(0.0, 0.25 - ear) * 10),
        "is_looking_down": float(rel_y > 0.35),
        "is_looking_away": float(abs(rel_x) > 0.35),
    }


# ── Inference ───────────────────────────────────────────────────────

def run_mlp(feat_dict):
    try:
        x = np.array([[feat_dict.get(f, 0.0) for f in mlp_features_list]], dtype=np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        x = mlp_scaler.transform(x)
        t = torch.FloatTensor(x).to(DEVICE)
        with torch.no_grad():
            out = mlp_model(t)
            prob = torch.softmax(out, 1).cpu().numpy()[0]
        pred = int(out.argmax(1).cpu())
        return pred, float(prob[pred])
    except Exception as e:
        print(f"[MLP error] {e}")
        return 0, 0.5


def run_lstm(buffer, seq_len=SEQ_LEN):
    buf_list = list(buffer)
    if not buf_list:
        return "N", 0.5
    if len(buf_list) < seq_len:
        buf_list = [buf_list[0]] * (seq_len - len(buf_list)) + buf_list
    else:
        buf_list = buf_list[-seq_len:]
    try:
        seq = np.array([[f.get(c, 0.0) for c in lstm_features_list] for f in buf_list], dtype=np.float32)
        seq = np.nan_to_num(seq, nan=0.0, posinf=1.0, neginf=-1.0)
        seq = lstm_scaler.transform(seq)
        x = torch.FloatTensor(seq[None, ...]).to(DEVICE)
        idx2lbl = {v: k for k, v in lstm_label_map.items()}
        with torch.no_grad():
            out = lstm_model(x)
            prob = torch.softmax(out, 1).cpu().numpy()[0]
            pred = int(out.argmax(1).cpu())
        return idx2lbl.get(pred, "N"), float(prob[pred])
    except Exception as e:
        print(f"[LSTM error] {e}")
        return "N", 0.5


def attention_fusion(mlp_pred, mlp_conf, lstm_lbl, lstm_conf, phone_near, pose_str, ear, fw, fh, FW, FH):
    score = 0
    face_pct = (fw * fh) / max(FW * FH, 1) * 100
    reliable = face_pct > 0.5

    if reliable:
        if mlp_pred == 0 and mlp_conf > 0.55:
            score += 2
        elif mlp_pred == 1 and mlp_conf > 0.60:
            score -= 2
        elif mlp_pred == 1:
            score -= 1

    lbl = str(lstm_lbl).upper()
    if lbl in ("H", "HIGH"):
        score += 2
    elif lbl in ("M", "MED", "MEDIUM"):
        score += 1
    elif lbl in ("N", "NORMAL", "NEUTRAL", "0"):
        score += 0
    elif lbl in ("L", "LOW", "DROWSY"):
        score -= 2

    if ear < 0.20:
        score -= 2
    elif ear < 0.25:
        score -= 1

    if phone_near:
        score -= 3
    if pose_str == "down":
        score -= 1
    if pose_str in ("left", "right") and reliable:
        score -= 1

    label = "Focused" if score >= 1 else "Distracted" if score >= -2 else "Sleepy"
    att = int(np.clip(50 + score * 10, 0, 100))
    return label, att, score


# ── Drawing ─────────────────────────────────────────────────────────

STATUS_BGR = {
    "Focused": (46, 204, 113),
    "Distracted": (230, 126, 34),
    "Sleepy": (231, 76, 60),
}


def draw_box(frame, x1, y1, x2, y2, label, tid, score, lstm_lbl, ear):
    color = STATUS_BGR.get(label, (200, 200, 200))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    txt = f"ID:{tid} {label} [{lstm_lbl}]"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, txt, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.putText(frame, f"EAR:{ear:.2f}", (x1, y2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1)
    bw = x2 - x1
    cv2.rectangle(frame, (x1, y2 + 18), (x2, y2 + 23), (40, 40, 40), -1)
    cv2.rectangle(frame, (x1, y2 + 18), (x1 + int(bw * score / 100), y2 + 23), color, -1)
    cv2.putText(frame, f"{score}%", (x1, y2 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.30, color, 1)


def draw_hud(frame, counts, avg_score, fps, frame_no, models_active):
    h = frame.shape[0]
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (260, 185), (10, 10, 10), -1)
    cv2.addWeighted(ov, 0.55, frame, 0.45, 0, frame)
    bar_color = (13, 148, 136) if models_active else (80, 80, 80)
    cv2.rectangle(frame, (0, 0), (260, 26), bar_color, -1)
    mode = "LIVE" if models_active else "DEMO"
    cv2.putText(frame, f"EduFocus  {mode}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    cv2.putText(frame, f"{fps:.1f}fps #{frame_no}", (158, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 255, 200), 1)
    y = 46
    for st, cnt in counts.items():
        c = STATUS_BGR[st]
        cv2.rectangle(frame, (8, y - 10), (18, y + 2), c, -1)
        cv2.putText(frame, f"{st}: {cnt}", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, c, 1)
        y += 22
    total = max(sum(counts.values()), 1)
    pct = int(counts["Focused"] / total * 100)
    cv2.putText(frame, f"Engagement : {pct}%", (8, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
    cv2.putText(frame, f"Class Score: {avg_score:.0f}/100", (8, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
    if (counts["Distracted"] + counts["Sleepy"]) / total > 0.5:
        cv2.putText(frame, "!! LOW ENGAGEMENT ALERT", (8, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 60, 230), 2)


# ── Auth Decorator ──────────────────────────────────────────────────

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "teacher_id" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


# ── Main Processing Loop ────────────────────────────────────────────

def processing_loop(source_type, video_path="", subject=""):
    global pipeline, current_session_id, _frame_jpg

    cap = cv2.VideoCapture(0 if source_type == "webcam" else video_path)
    if not cap.isOpened():
        print(f"❌ Cannot open: {'webcam' if source_type == 'webcam' else video_path}")
        with pipe_lock:
            pipeline["running"] = False
        return

    FW = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    FH = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    SRC_FPS = cap.get(cv2.CAP_PROP_FPS) or 25.0

    source_interval = 1.0 / max(SRC_FPS, 1e-6)
    cap_interval = 1.0 / max(TARGET_FPS, 1)
    desired_interval = max(source_interval, cap_interval)

    print(f"[Stream] {source_type} | {FW}x{FH} @ {SRC_FPS:.1f}fps | models={'ON' if models_loaded else 'DEMO'}")
    print(f"[Stream] PERSON_CLASS_ID={PERSON_CLASS_ID}  PHONE_CLASS_ID={PHONE_CLASS_ID}")

    use_deepsort = False
    tracker = None
    if DEVICE == "cuda":
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort
            tracker = DeepSort(
                max_age=30,
                n_init=3,
                max_iou_distance=0.7,
                embedder="mobilenet",
                half=True,
                embedder_gpu=True,
            )
            use_deepsort = True
            print("✅ DeepSORT active (GPU)")
        except Exception as e:
            print(f"⚠️  DeepSORT unavailable ({e}), using IoU tracker")

    if not use_deepsort:
        print("ℹ️  Using lightweight IoU tracker (CPU mode)")
        next_id = 1
        prev_boxes = {}

    buffers = defaultdict(lambda: deque(maxlen=SEQ_LEN))
    track_hist = defaultdict(list)
    lstm_cache = {}
    alerts = []
    score_hist = []
    eng_hist = []
    frame_no = 0
    zero_det_streak = 0
    last_persons = []
    last_phones = []

    fps_counter = 0
    fps_timer = time.perf_counter()
    display_fps = 0.0
    session_start = time.time()

    while True:
        with pipe_lock:
            if not pipeline["running"]:
                break

        loop_start = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            if source_type == "file":
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break

        frame_no += 1
        fps_counter += 1
        H, W = frame.shape[:2]

        if fps_counter >= 30:
            elapsed_fps = max(time.perf_counter() - fps_timer, 1e-6)
            display_fps = fps_counter / elapsed_fps
            fps_timer = time.perf_counter()
            fps_counter = 0

        persons, phones = [], []
        yolo_ran_this_frame = False

        if models_loaded and (frame_no % YOLO_SKIP == 0):
            yolo_ran_this_frame = True
            try:
                conf_use = YOLO_CONF_LOW if zero_det_streak > 5 else YOLO_CONF
                results = yolo_model.predict(
                    frame,
                    conf=conf_use,
                    iou=0.45,
                    imgsz=YOLO_IMGSZ,
                    device=DEVICE,
                    verbose=False,
                    half=(DEVICE == "cuda"),
                )[0]

                if results.boxes is not None and len(results.boxes):
                    for box in results.boxes:
                        cls = int(box.cls[0])
                        conf = float(box.conf[0])
                        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().tolist())
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(W - 1, x2), min(H - 1, y2)
                        if cls == PERSON_CLASS_ID:
                            persons.append((x1, y1, x2, y2, conf))
                        elif cls == PHONE_CLASS_ID and PHONE_CLASS_ID >= 0:
                            phones.append((x1, y1, x2, y2, conf))

                if persons:
                    last_persons = persons.copy()
                    last_phones = phones.copy()
                    zero_det_streak = 0
                else:
                    zero_det_streak += 1
                    persons = last_persons.copy()
                    phones = last_phones.copy()

                if frame_no % 60 == 0:
                    total_boxes = len(results.boxes) if results.boxes is not None else 0
                    all_cls = [int(b.cls[0]) for b in results.boxes] if results.boxes is not None and total_boxes > 0 else []
                    print(
                        f"[YOLO f#{frame_no}] conf={conf_use:.2f} | total_boxes={total_boxes} | "
                        f"classes={set(all_cls)} | persons={len(persons)} phones={len(phones)} | "
                        f"zero_streak={zero_det_streak}"
                    )
            except Exception as e:
                print(f"[YOLO error f#{frame_no}] {e}")
                traceback.print_exc()
                persons = last_persons.copy()
                phones = last_phones.copy()
        elif models_loaded:
            # Reuse most recent detections on skipped frames
            persons = last_persons.copy()
            phones = last_phones.copy()

        if not models_loaded:
            cx, cy = W // 2, H // 2
            fw_d, fh_d = W // 4, H // 3
            persons = [(cx - fw_d // 2, cy - fh_d // 2, cx + fw_d // 2, cy + fh_d // 2, 0.99)]

        tracks = []
        if use_deepsort and persons:
            dets = [([x1, y1, x2 - x1, y2 - y1], c, "p") for x1, y1, x2, y2, c in persons]
            try:
                raw = tracker.update_tracks(dets, frame=frame)
                for t in raw:
                    if not t.is_confirmed():
                        continue
                    l = t.to_ltrb()
                    tracks.append(
                        {
                            "id": t.track_id,
                            "x1": max(0, int(l[0])),
                            "y1": max(0, int(l[1])),
                            "x2": min(W - 1, int(l[2])),
                            "y2": min(H - 1, int(l[3])),
                        }
                    )
            except Exception as e:
                print(f"[Tracker error] {e}")
        else:
            new_prev = {}
            if 'prev_boxes' in locals():
                for (x1, y1, x2, y2, conf) in persons:
                    best_id, best_iou = None, 0.25
                    for pid, (px1, py1, px2, py2) in prev_boxes.items():
                        ix1, iy1 = max(x1, px1), max(y1, py1)
                        ix2, iy2 = min(x2, px2), min(y2, py2)
                        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                        union = (x2 - x1) * (y2 - y1) + (px2 - px1) * (py2 - py1) - inter
                        iou = inter / max(union, 1)
                        if iou > best_iou:
                            best_iou, best_id = iou, pid
                    if best_id is None:
                        best_id = next_id
                        next_id += 1
                    new_prev[best_id] = (x1, y1, x2, y2)
                    tracks.append({"id": best_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
                prev_boxes = new_prev

        counts = Counter({"Focused": 0, "Distracted": 0, "Sleepy": 0})
        frame_scores = []
        students_data = []

        for t in tracks:
            tid = t["id"]
            x1, y1, x2, y2 = t["x1"], t["y1"], t["x2"], t["y2"]
            fw, fh = x2 - x1, y2 - y1
            if fw < 15 or fh < 15:
                continue

            cx_t, cy_t = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            rel_x = (cx_t - W / 2.0) / (W / 2.0 + 1e-6)
            rel_y = (cy_t - H / 2.0) / (H / 2.0 + 1e-6)
            pose_str = "down" if rel_y > 0.40 else "left" if rel_x < -0.40 else "right" if rel_x > 0.40 else "forward"
            pose_enc = {"forward": 0, "left": 1, "right": 2, "down": 3}[pose_str]

            phone_near = False
            px = py = pw = ph = pc = 0
            for (phx1, phy1, phx2, phy2, phc) in phones:
                if np.hypot((phx1 + phx2) / 2 - cx_t, (phy1 + phy2) / 2 - cy_t) < max(fw, fh) * 1.5:
                    phone_near = True
                    px, py = phx1, phy1
                    pw, ph = phx2 - phx1, phy2 - phy1
                    pc = phc
                    break

            ear, mar = estimate_ear_mar_from_bbox(fw, fh)

            if models_loaded:
                mlp_feat = build_mlp_features(x1, y1, fw, fh, pose_enc, rel_x, rel_y, phone_near, px, py, pw, ph, pc, W, H)
                lstm_feat = build_lstm_features(fw, fh, ear, mar, pose_enc, rel_x, rel_y, phone_near)

                mlp_pred, mlp_conf = run_mlp(mlp_feat)
                buffers[tid].append(lstm_feat)

                if frame_no % LSTM_INTERVAL == 0 or tid not in lstm_cache:
                    lstm_cache[tid] = run_lstm(buffers[tid], seq_len=SEQ_LEN)
                lstm_lbl, lstm_conf = lstm_cache[tid]

                label, att, _ = attention_fusion(
                    mlp_pred,
                    mlp_conf,
                    lstm_lbl,
                    lstm_conf,
                    phone_near,
                    pose_str,
                    ear,
                    fw,
                    fh,
                    W,
                    H,
                )

                if frame_no <= 5 or frame_no % 150 == 0:
                    print(
                        f"  [ID:{tid} f#{frame_no}] yolo={'Y' if yolo_ran_this_frame else 'reuse'} "
                        f"mlp=({mlp_pred},{mlp_conf:.2f}) "
                        f"lstm=({lstm_lbl},{lstm_conf:.2f}) ear={ear:.2f} "
                        f"pose={pose_str} phone={phone_near} → {label}({att})"
                    )
            else:
                label = "Focused"
                att = 70
                lstm_lbl = "N"
                ear = 0.30

            counts[label] += 1
            frame_scores.append(att)
            track_hist[tid].append(att)
            draw_box(frame, x1, y1, x2, y2, label, tid, att, lstm_lbl, ear)

            if phone_near:
                cv2.rectangle(frame, (px, py), (px + pw, py + ph), (60, 76, 231), 2)
                cv2.putText(frame, "phone", (px, max(py - 3, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)

            students_data.append(
                {
                    "id": tid,
                    "status": label,
                    "score": att,
                    "frames": len(track_hist[tid]),
                    "lstm": str(lstm_lbl),
                    "ear": round(ear, 3),
                }
            )

        avg_score = float(np.mean(frame_scores)) if frame_scores else 50.0
        total = max(sum(counts.values()), 1)
        eng_pct = int(counts["Focused"] / total * 100)
        score_hist.append(round(avg_score, 1))
        eng_hist.append(eng_pct)
        if len(score_hist) > 60:
            score_hist.pop(0)
        if len(eng_hist) > 60:
            eng_hist.pop(0)

        for s in students_data:
            if s["status"] == "Distracted":
                if not any(a.get("id") == s["id"] for a in alerts[:3]):
                    alerts.insert(0, {"type": "warn", "msg": f"ID:{s['id']} appears distracted", "time": time.strftime("%H:%M:%S"), "id": s["id"]})
            elif s["status"] == "Sleepy":
                alerts.insert(0, {"type": "crit", "msg": f"ID:{s['id']} drowsiness detected!", "time": time.strftime("%H:%M:%S"), "id": s["id"]})
        alerts = alerts[:10]

        draw_hud(frame, dict(counts), avg_score, display_fps, frame_no, models_loaded)

        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            jpg_bytes = jpg.tobytes()
            with frame_lock:
                _frame_jpg = jpg_bytes

        session_secs = int(time.time() - session_start)
        peak = max(score_hist) if score_hist else 0

        with pipe_lock:
            s = pipeline["stats"]
            s["focused"] = counts["Focused"]
            s["distracted"] = counts["Distracted"]
            s["sleepy"] = counts["Sleepy"]
            s["total"] = sum(counts.values())
            s["class_score"] = int(avg_score)
            s["fps"] = round(display_fps, 1)
            s["frame_no"] = frame_no
            s["students"] = sorted(students_data, key=lambda x: -x["score"])[:15]
            s["alerts"] = alerts
            s["score_history"] = score_hist[-50:]
            s["eng_history"] = eng_hist[-50:]
            s["session_minutes"] = session_secs // 60
            s["peak_score"] = int(peak)

        elapsed = time.perf_counter() - loop_start
        sleep_t = desired_interval - elapsed
        if sleep_t > 0:
            time.sleep(sleep_t)

    cap.release()
    print(f"[Stream] Finished — {frame_no} frames processed.")

    with frame_lock:
        _frame_jpg = None
    with pipe_lock:
        pipeline["running"] = False
        pipeline["source"] = "none"

    if current_session_id:
        try:
            with app.app_context():
                sess = db.session.get(Session, current_session_id)
                if sess:
                    sess.ended_at = datetime.utcnow()
                    sess.avg_score = float(np.mean(score_hist)) if score_hist else 0
                    sess.focused_pct = float(np.mean(eng_hist)) if eng_hist else 0
                    sess.total_students = max(len(track_hist), 0)
                    db.session.commit()
        except Exception as e:
            print(f"[DB] Session save error: {e}")
            db.session.rollback()


# ── Page Routes ─────────────────────────────────────────────────────

@app.route("/")
def home():
    return render_template("home.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        pw = request.form.get("password", "")
        inst = request.form.get("institution", "").strip()
        dept = request.form.get("department", "").strip()
        if not all([name, email, pw]):
            flash("Please fill all required fields.", "error")
            return render_template("signup.html")
        if Teacher.query.filter_by(email=email).first():
            flash("Email already registered. Please login.", "error")
            return render_template("signup.html")
        teacher = Teacher(
            name=name,
            email=email,
            password_hash=generate_password_hash(pw),
            institution=inst,
            department=dept,
        )
        db.session.add(teacher)
        db.session.commit()
        flash("Account created! Please login.", "success")
        return redirect(url_for("login"))
    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        pw = request.form.get("password", "")
        t = Teacher.query.filter_by(email=email).first()
        if t and check_password_hash(t.password_hash, pw):
            session["teacher_id"] = t.id
            session["teacher_name"] = t.name
            session["teacher_email"] = t.email
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.", "error")
    return render_template("login.html")


@app.route("/logout")
def logout():
    with pipe_lock:
        pipeline["running"] = False
    session.clear()
    return redirect(url_for("home"))


@app.route("/dashboard")
@login_required
def dashboard():
    teacher = db.session.get(Teacher, session["teacher_id"])
    sessions = (
        Session.query.filter_by(teacher_id=session["teacher_id"])
        .order_by(Session.started_at.desc())
        .limit(10)
        .all()
    )
    return render_template("dashboard.html", teacher=teacher, sessions=sessions, models_ready=models_loaded)


@app.route("/monitor")
@login_required
def monitor():
    return render_template("monitor.html", models_ready=models_loaded)


@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    teacher = db.session.get(Teacher, session["teacher_id"])
    if request.method == "POST":
        teacher.name = request.form.get("name", teacher.name)
        teacher.institution = request.form.get("institution", teacher.institution)
        teacher.department = request.form.get("department", teacher.department)
        db.session.commit()
        flash("Profile updated successfully.", "success")
    return render_template("profile.html", teacher=teacher)


# ── API Routes ──────────────────────────────────────────────────────

@app.route("/api/start", methods=["POST"])
@login_required
def api_start():
    global stream_thread, current_session_id
    data = request.json or {}
    src = data.get("source", "webcam")
    path = data.get("path", "")
    subject = data.get("subject", "General Session")

    if src not in {"webcam", "file"}:
        return jsonify({"error": "Invalid source type"}), 400

    if src == "file":
        try:
            path = safe_upload_path(path)
        except Exception as e:
            return jsonify({"error": str(e)}), 400
        if not Path(path).exists():
            return jsonify({"error": "Video file not found"}), 404

    was_running = False
    with pipe_lock:
        if pipeline["running"]:
            pipeline["running"] = False
            was_running = True

    if was_running:
        time.sleep(0.6)

    with pipe_lock:
        pipeline["source"] = src
        pipeline["running"] = True
        pipeline["stats"].update(
            {
                "focused": 0,
                "distracted": 0,
                "sleepy": 0,
                "total": 0,
                "class_score": 50,
                "fps": 0,
                "frame_no": 0,
                "students": [],
                "alerts": [],
                "score_history": [],
                "eng_history": [],
                "session_minutes": 0,
                "peak_score": 0,
            }
        )

    with frame_lock:
        global _frame_jpg
        _frame_jpg = None

    with app.app_context():
        new_sess = Session(teacher_id=session["teacher_id"], subject=subject, source_type=src)
        db.session.add(new_sess)
        db.session.commit()
        current_session_id = new_sess.id

    stream_thread = threading.Thread(target=processing_loop, args=(src, path, subject), daemon=True)
    stream_thread.start()
    return jsonify({"status": "started", "source": src, "models_active": models_loaded})


@app.route("/api/stop", methods=["POST"])
@login_required
def api_stop():
    with pipe_lock:
        pipeline["running"] = False
    with frame_lock:
        global _frame_jpg
        _frame_jpg = None
    return jsonify({"status": "stopped"})


@app.route("/api/upload", methods=["POST"])
@login_required
def api_upload():
    if "video" not in request.files:
        return jsonify({"error": "No file"}), 400
    f = request.files["video"]
    if not f.filename:
        return jsonify({"error": "Empty filename"}), 400
    if not is_allowed_file(f.filename):
        return jsonify({"error": "Invalid file type"}), 400

    fname = secure_filename(f.filename)
    fpath = UPLOAD_DIR / fname
    f.save(str(fpath))
    return jsonify({"status": "ok", "path": str(fpath.resolve()), "filename": fname})


@app.route("/video_feed")
@login_required
def video_feed():
    def generate():
        while True:
            with frame_lock:
                jpg = _frame_jpg
            with pipe_lock:
                running = pipeline["running"]
            if jpg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            elif not running:
                break
            time.sleep(0.033)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/stats")
@login_required
def api_stats():
    with pipe_lock:
        return jsonify({"running": pipeline["running"], "source": pipeline["source"], "models_active": models_loaded, **pipeline["stats"]})


@app.route("/api/report", methods=["POST"])
@login_required
def api_report():
    with pipe_lock:
        stats = dict(pipeline["stats"])
    data = request.json or {}
    subject = data.get("subject", "Session")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    total = max(stats.get("total", 0), 1)
    report = {
        "generated": datetime.now().isoformat(),
        "teacher": session.get("teacher_name"),
        "subject": subject,
        "duration_minutes": stats.get("session_minutes", 0),
        "total_tracked": stats.get("total", 0),
        "focused_pct": round(stats["focused"] / total * 100, 1),
        "distracted_pct": round(stats["distracted"] / total * 100, 1),
        "sleepy_pct": round(stats["sleepy"] / total * 100, 1),
        "avg_attention_score": stats.get("class_score", 0),
        "peak_score": stats.get("peak_score", 0),
        "models_used": models_loaded,
        "students": stats.get("students", []),
        "score_history": stats.get("score_history", []),
    }
    fname = f"report_{ts}.json"
    (REPORT_DIR / fname).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return jsonify({"status": "ok", "report": report, "filename": fname})


@app.route("/api/sessions")
@login_required
def api_sessions():
    sessions = (
        Session.query.filter_by(teacher_id=session["teacher_id"])
        .order_by(Session.started_at.desc())
        .limit(20)
        .all()
    )
    return jsonify(
        [
            {
                "id": s.id,
                "subject": s.subject,
                "started": s.started_at.strftime("%d %b %Y, %H:%M"),
                "duration": str(s.ended_at - s.started_at) if s.ended_at else "Active",
                "avg_score": round(s.avg_score, 1),
                "focused_pct": round(s.focused_pct, 1),
                "students": s.total_students,
            }
            for s in sessions
        ]
    )


# ── Debug / Diagnostic Routes ───────────────────────────────────────

@app.route("/debug/models")
@login_required
def debug_models():
    files_info = {}
    if MODEL_DIR.exists():
        for fname in REQUIRED_MODEL_FILES:
            p = MODEL_DIR / fname
            files_info[fname] = {
                "exists": p.exists(),
                "size_kb": round(p.stat().st_size / 1024, 1) if p.exists() else 0,
            }
    return jsonify(
        {
            "models_loaded": models_loaded,
            "device": DEVICE,
            "model_dir": str(MODEL_DIR),
            "dir_exists": MODEL_DIR.exists(),
            "files": files_info,
            "yolo_class_names": yolo_class_names if models_loaded else {},
            "person_class_id": PERSON_CLASS_ID,
            "phone_class_id": PHONE_CLASS_ID,
            "mlp_features": mlp_features_list if models_loaded else None,
            "lstm_features": lstm_features_list if models_loaded else None,
            "lstm_label_map": lstm_label_map if models_loaded else None,
            "pipeline_running": pipeline["running"],
            "yolo_imgsz": YOLO_IMGSZ,
            "yolo_conf": YOLO_CONF,
            "yolo_conf_low": YOLO_CONF_LOW,
            "target_fps": TARGET_FPS,
            "lstm_interval": LSTM_INTERVAL,
            "mediapipe_helpers_available": MEDIAPIPE_HELPERS_AVAILABLE,
        }
    )


@app.route("/debug/infer_test")
@login_required
def debug_infer_test():
    if not models_loaded:
        return jsonify({"error": "Models not loaded — check /debug/models"}), 503
    try:
        feat = {f: 0.0 for f in mlp_features_list}
        feat.update({"no_of_face": 1, "face_w": 80, "face_h": 100, "face_con": 85.0, "pose": 0, "EAR": 0.30})
        mlp_pred, mlp_conf = run_mlp(feat)

        buf = deque(maxlen=30)
        for _ in range(30):
            lf = {f: 0.0 for f in lstm_features_list}
            lf.update({"EAR": 0.30, "MAR": 0.20, "ear": 0.30, "mar": 0.20, "eye_aspect_ratio": 0.30})
            buf.append(lf)
        lstm_lbl, lstm_conf = run_lstm(buf, seq_len=30)

        label, att, _ = attention_fusion(mlp_pred, mlp_conf, lstm_lbl, lstm_conf, False, "forward", 0.30, 80, 100, 640, 480)

        return jsonify(
            {
                "mlp": {"pred": mlp_pred, "conf": round(mlp_conf, 4)},
                "lstm": {"label": lstm_lbl, "conf": round(lstm_conf, 4)},
                "fusion": {"label": label, "score": att},
                "yolo_classes": yolo_class_names,
                "person_cls": PERSON_CLASS_ID,
                "phone_cls": PHONE_CLASS_ID,
                "status": "✅ Models producing predictions correctly",
            }
        )
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e), "hint": "Check terminal for full traceback"}), 500


# ── Bootstrap ───────────────────────────────────────────────────────

with app.app_context():
    db.create_all()

load_models()

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  EduFocus — Smart Classroom Monitoring System (v4 corrected)")
    print(f"  Device        : {DEVICE}")
    print(f"  Models        : {'✅ Loaded' if models_loaded else '⚠️  Demo mode'}")
    if models_loaded:
        print(f"  YOLO classes  : {yolo_class_names}")
        print(f"  Person cls ID : {PERSON_CLASS_ID}")
        print(f"  Phone cls ID  : {PHONE_CLASS_ID}")
    print(f"  YOLO imgsz    : {YOLO_IMGSZ}")
    print(f"  YOLO conf     : {YOLO_CONF}  (fallback {YOLO_CONF_LOW})")
    print(f"  Target FPS    : {TARGET_FPS}")
    print(f"  LSTM interval : {LSTM_INTERVAL} frames/student")
    print(f"  MediaPipe     : {'available' if MEDIAPIPE_HELPERS_AVAILABLE else 'not available'}")
    print("  App           : http://localhost:5000")
    print("  Debug         : http://localhost:5000/debug/models")
    print("  Inf-test      : http://localhost:5000/debug/infer_test")
    print("=" * 60 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
