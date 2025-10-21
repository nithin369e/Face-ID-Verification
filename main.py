#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import glob
import cv2
import csv
import time
import math
import argparse
from collections import deque
from datetime import datetime
import pathlib
import numpy as np

import face_recognition
from extract_photo import extract_photo_from_pdf
from extract_details import extract_resume_details
from liveness.silent_spoof import SilentSpoofDetector  # ✅ Liveness

# ==================== Defaults (tuned stricter) ====================
SIMILARITY_THRESHOLD = 0.50      # stricter default
LIVENESS_THRESHOLD   = 0.80
LIVE_WINDOW          = 5         # frames for rolling avg liveness
LIVE_WARMUP_FRAMES   = 3         # consecutive live frames required before challenges
ACCEPT_VOTE_WINDOW   = 5         # N (frames used for match voting)
ACCEPT_VOTE_NEED     = 4         # M (<=N) required as matches to accept
CAPTURE_COOLDOWN     = 5         # seconds between saved match shots
SPOOF_SAVE_COOLDOWN  = 4         # seconds between spoof frames saves
MIN_FACE_W, MIN_FACE_H = 120, 120

# Active challenges (anti-photo)
REQUIRE_BLINKS_DEFAULT = 1       # require at least this many blinks
REQUIRE_YAW_DEFAULT    = 12.0    # degrees of yaw change required

LOG_FILE         = "logs/match_log.csv"
MATCHED_FOLDER   = "matched_faces"
SPOOF_FRAMES_DIR = "logs/spoof_frames"
RESUME_PDF       = "resume.pdf"
RESUME_IMG       = "images/resume_image.jpg"

BASE_DIR   = pathlib.Path(__file__).parent.resolve()
MODEL_DIR_DEFAULT  = str(BASE_DIR / "models" / "anti_spoof")
# ===================================================================


def ensure_dirs():
    os.makedirs("images", exist_ok=True)
    os.makedirs(MATCHED_FOLDER, exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs(SPOOF_FRAMES_DIR, exist_ok=True)


def init_log():
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, mode='w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(["Time", "State", "Distance", "LiveScore", "AvgLive", "Notes"])


def log_row(state, distance, live_score, avg_live, notes=""):
    with open(LOG_FILE, mode='a', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            state,
            "" if distance is None else f"{distance:.3f}",
            "" if live_score is None else f"{live_score:.3f}",
            "" if avg_live is None else f"{avg_live:.3f}",
            notes
        ])


def pick_best_face(face_locs, frame_w, frame_h):
    if not face_locs:
        return None
    cx, cy = frame_w / 2, frame_h / 2
    def score(loc):
        t, r, b, l = loc
        w, h = r - l, b - t
        area = w * h
        fx, fy = (l + r) / 2, (t + b) / 2
        center_penalty = ((fx - cx) ** 2 + (fy - cy) ** 2) ** 0.5
        return (area, -center_penalty)
    return max(face_locs, key=score)


# ---------- Snapshots / key handling ----------
def save_snapshot(image, prefix="snapshot", folder="logs"):
    os.makedirs(folder, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_path = os.path.join(folder, f"{prefix}_{ts}.jpg")
    cv2.imwrite(out_path, image)
    print(f"[💾] Snapshot saved: {out_path}")

def save_face_crop(frame, box, prefix="live_face", folder="logs"):
    os.makedirs(folder, exist_ok=True)
    t, r, b, l = box
    h, w = frame.shape[:2]
    pad = 8
    t = max(0, t - pad); l = max(0, l - pad)
    b = min(h, b + pad); r = min(w, r + pad)
    crop = frame[t:b, l:r]
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = os.path.join(folder, f"{prefix}_{ts}.jpg")
    cv2.imwrite(path, crop)
    print(f"[💾] Live face crop saved: {path}")

def handle_keypress(key, image_to_save, frame=None, box=None, args=None):
    """Return True to quit; 's' saves snapshot, 'c' saves current face crop. m/[/] tunes liveness."""
    if key == ord('s'):
        save_snapshot(image_to_save); return False
    if key == ord('c') and frame is not None and box is not None:
        save_face_crop(frame, box); return False
    if args is not None:
        if key == ord('m'):
            args.live_mode = "lower_is_live" if args.live_mode == "higher_is_live" else "higher_is_live"
            print(f"[INFO] live-mode -> {args.live_mode}")
        elif key == ord('['):
            args.live_th = max(0.05, round(args.live_th - 0.02, 2))
            print(f"[INFO] live-th  -> {args.live_th}")
        elif key == ord(']'):
            args.live_th = min(0.95, round(args.live_th + 0.02, 2))
            print(f"[INFO] live-th  -> {args.live_th}")
    return key == ord('q')
# ------------------------------------------------


# ---------- Model discovery helpers ----------
def _normalize_model_files(model_dir: str):
    if not os.path.isdir(model_dir):
        return
    for name in list(os.listdir(model_dir)):
        src = os.path.join(model_dir, name)
        if not os.path.isfile(src):
            continue
        base, ext = os.path.splitext(name)
        if ext.lower() == ".txt" and base.lower().endswith(".pth"):
            os.replace(src, os.path.join(model_dir, base[:-4] + ".pth"))
        if ext.lower() == ".pth" and base.endswith(" "):
            os.replace(src, os.path.join(model_dir, base.rstrip() + ".pth"))

def _list_pths(model_dir: str):
    _normalize_model_files(model_dir)
    return glob.glob(os.path.join(model_dir, "*.pth"))

def _auto_find_model_dir(preferred_dir: str):
    tried, candidates = [], []
    if preferred_dir:
        candidates.append(preferred_dir)
    candidates.append(MODEL_DIR_DEFAULT)
    home = str(pathlib.Path.home())
    candidates.append(os.path.join(home, "Downloads", "face_verification", "face_verification", "models", "anti_spoof"))
    candidates.append(os.path.join(home, "Downloads"))
    for c in candidates:
        tried.append(c)
        if os.path.isdir(c):
            files = _list_pths(c)
            if files:
                return c, files, tried
    return None, [], tried
# ---------------------------------------------


# ---------- Resume / encoding ----------
def extract_known_encoding(path, out_img_path):
    """
    Accepts either a PDF (extracts headshot) or an image file directly.
    Uses a stronger encoder (model='large', jitters=8) for the reference image.
    """
    low = path.lower()
    if low.endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
        img_path = path
    else:
        if not os.path.exists(path):
            print(f"❌ Resume not found: {path}")
            return None
        if not extract_photo_from_pdf(path, out_img_path):
            print("❌ Could not extract image from resume.")
            return None
        img_path = out_img_path

    img = face_recognition.load_image_file(img_path)
    locs = face_recognition.face_locations(img, model="cnn")
    if not locs:
        locs = face_recognition.face_locations(img, model="hog")
    if not locs:
        print("❌ No face found in resume image.")
        return None
    if len(locs) > 1:
        locs = [max(locs, key=lambda b: (b[2]-b[0])*(b[1]-b[3]))]

    encs = face_recognition.face_encodings(img, known_face_locations=locs, num_jitters=8, model="large")
    if len(encs) != 1:
        print("❌ The resume image must contain exactly one clear face.")
        return None
    print("✅ Face encoding loaded from resume (robust).")
    return encs[0]
# ---------------------------------------------


# ---------- Head pose & blink (active challenges) ----------
# 3D model points for solvePnP (approx from generic face model)
MODEL_POINTS_3D = np.array([
    (0.0,   0.0,   0.0),     # nose tip
    (0.0,  -330.0, -65.0),   # chin
    (-225.0, 170.0, -135.0), # left eye left corner
    (225.0,  170.0, -135.0), # right eye right corner
    (-150.0, -150.0, -125.0),# left mouth corner
    (150.0,  -150.0, -125.0) # right mouth corner
], dtype=np.float64)

def _landmark_points_2d(landmarks, im_shape):
    # Use: nose_tip, chin, left_eye_left_corner, right_eye_right_corner, left_mouth, right_mouth
    def center_of(points): return np.mean(points, axis=0)

    nose_tip   = center_of(landmarks["nose_tip"])
    chin       = center_of(landmarks["chin"])
    left_eye   = landmarks["left_eye"][0]
    right_eye  = landmarks["right_eye"][-1]
    left_mouth = landmarks["top_lip"][0]
    right_mouth= landmarks["top_lip"][-1]

    pts = np.array([nose_tip, chin, left_eye, right_eye, left_mouth, right_mouth], dtype=np.float64)
    return pts

def estimate_head_pose_yaw(frame, landmarks):
    image_points = _landmark_points_2d(landmarks, frame.shape)
    h, w = frame.shape[:2]
    focal = w
    center = (w / 2, h / 2)
    camera_matrix = np.array([[focal, 0, center[0]],
                              [0, focal, center[1]],
                              [0,     0,       1]], dtype="double")
    dist_coeffs = np.zeros((4, 1))  # assume no lens distortion
    success, rotation_vector, translation_vector = cv2.solvePnP(
        MODEL_POINTS_3D, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return None
    rmat, _ = cv2.Rodrigues(rotation_vector)
    sy = math.sqrt(rmat[0,0]*rmat[0,0] + rmat[1,0]*rmat[1,0])
    yaw = math.degrees(math.atan2(rmat[2,0], sy))  # yaw in degrees
    return yaw

def eye_aspect_ratio(eye):
    # eye is list of 6 (x,y) points
    p = np.array(eye, dtype=np.float32)
    A = np.linalg.norm(p[1] - p[5])
    B = np.linalg.norm(p[2] - p[4])
    C = np.linalg.norm(p[0] - p[3])
    return (A + B) / (2.0 * C + 1e-6)

def detect_blink(landmarks, ear_thresh=0.21):
    le = landmarks["left_eye"]; re = landmarks["right_eye"]
    ear_l = eye_aspect_ratio(le)
    ear_r = eye_aspect_ratio(re)
    ear = (ear_l + ear_r) / 2.0
    return ear < ear_thresh, ear
# --------------------------------------------------------------


def draw_fps(frame, t0):
    fps = 1.0 / max(1e-6, (time.time() - t0))
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def safe_face_locations(rgb_frame, prefer_model="cnn"):
    try:
        return face_recognition.face_locations(rgb_frame, model=prefer_model)
    except Exception:
        return face_recognition.face_locations(rgb_frame, model="hog")


def maybe_resize(frame, max_side=960):
    h, w = frame.shape[:2]
    side = max(h, w)
    if max_side <= 0 or side <= max_side:
        return frame, 1.0
    ratio = max_side / float(side)
    new_w, new_h = int(w * ratio), int(h * ratio)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA), ratio


def scale_box(box, inv_ratio):
    t, r, b, l = box
    return int(t * inv_ratio), int(r * inv_ratio), int(b * inv_ratio), int(l * inv_ratio)


def _scale_box_for_view(box, ratio):
    t, r, b, l = box
    return (int(l*ratio), int(t*ratio)), (int(r*ratio), int(b*ratio))


def main():
    # -------- CLI Args --------
    parser = argparse.ArgumentParser(description="Face Verification with Liveness + Active Challenges")
    parser.add_argument("--cam", type=int, default=0, help="Webcam index (0/1/2...)")
    parser.add_argument("--hog", action="store_true", help="Force HOG detector (CPU friendly).")
    parser.add_argument("--sim-th", type=float, default=SIMILARITY_THRESHOLD, help="Similarity threshold (distance).")
    parser.add_argument("--live-th", type=float, default=LIVENESS_THRESHOLD, help="Liveness avg threshold.")
    parser.add_argument("--live-win", type=int, default=LIVE_WINDOW, help="Window for liveness averaging.")
    parser.add_argument("--live-warmup", type=int, default=LIVE_WARMUP_FRAMES, help="Consecutive live frames required before challenges.")
    parser.add_argument("--accept-window", type=int, default=ACCEPT_VOTE_WINDOW, help="N frames used for match voting.")
    parser.add_argument("--accept-need", type=int, default=ACCEPT_VOTE_NEED, help="M frames (<=N) required as matches to accept.")
    parser.add_argument("--model-dir", type=str, default=MODEL_DIR_DEFAULT, help="Folder containing *.pth models.")
    parser.add_argument("--no-liveness", action="store_true", help="Disable liveness.")
    parser.add_argument("--liveness-input", choices=["bgr", "rgb"], default="bgr", help="Color space for liveness.")
    parser.add_argument("--live-mode", choices=["higher_is_live", "lower_is_live"], default="higher_is_live", help="Interpretation of liveness score.")
    parser.add_argument("--max-side", type=int, default=960, help="Resize camera frames; 0 disables.")
    parser.add_argument("--min-face", type=int, nargs=2, default=[MIN_FACE_W, MIN_FACE_H], help="Minimum face size (w h).")
    parser.add_argument("--resume", type=str, default=RESUME_PDF, help="Path to resume PDF OR a face image (.jpg/.png).")
    parser.add_argument("--require-blinks", type=int, default=REQUIRE_BLINKS_DEFAULT, help="Active challenge: number of blinks required.")
    parser.add_argument("--require-yaw", type=float, default=REQUIRE_YAW_DEFAULT, help="Active challenge: degrees of yaw change required.")
    parser.add_argument("--verbose", action="store_true", help="Print extra debug info.")
    args = parser.parse_args()

    # -------- Setup --------
    ensure_dirs()
    init_log()

    # Resume details (console info only)
    try:
        if args.resume.lower().endswith(".pdf"):
            details = extract_resume_details(args.resume)
            print("\n[📄 Extracted Resume Info]")
            for k, v in details.items():
                if isinstance(v, list):
                    for item in v:
                        print(f"- {item}")
                else:
                    print(f"{k.capitalize()}: {v}")
    except Exception as e:
        print(f"[WARN] Failed to extract resume details: {e}")

    known_encoding = extract_known_encoding(args.resume, RESUME_IMG)

    # ---- Liveness (optional) ----
    spoof = None
    effective_model_dir = None
    found_models = []
    if not args.no_liveness:
        effective_model_dir, found_models, tried = _auto_find_model_dir(args.model_dir)
        print("\n[DEBUG] Model search tried:")
        for t in tried:
            print(" -", t)
        if not found_models:
            print(f"\n[FATAL] No .pth files found. Put models in one of the paths above or run with --no-liveness.")
            sys.exit(1)
        try:
            spoof = SilentSpoofDetector(model_dir=effective_model_dir, threshold=args.live_th)
            print(f"[INFO] Anti-spoof models loaded: {len(found_models)} from {effective_model_dir}")
        except Exception as e:
            print(f"[FATAL] Could not initialize liveness: {e}")
            sys.exit(1)

    # Open camera
    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"[FATAL] Could not open camera index {args.cam}")
        sys.exit(1)

    print("\n[INFO] Starting live facial recognition with active challenges ...")
    print("Hotkeys: q=quit, s=snapshot, c=crop, m=toggle live-mode, [ / ] adjust live-th\n")

    live_scores_window = deque(maxlen=max(1, args.live_win))
    match_votes = deque(maxlen=max(1, args.accept_window))
    last_capture_time = 0.0
    last_state = "Idle"
    last_spoof_save_ts = 0.0
    live_streak = 0  # consecutive frames above liveness threshold
    prefer_model = "hog" if args.hog else "cnn"

    # Challenge state
    blink_consec = 0   # consecutive frames eyes closed
    blink_count  = 0   # accepted blinks
    yaw_ref      = None
    yaw_delta    = 0.0

    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to read from camera.")
            break

        h0, w0 = frame.shape[:2]
        ratio = 1.0
        view = frame
        if args.max_side and args.max_side > 0:
            view, ratio = maybe_resize(frame, args.max_side)

        if known_encoding is None:
            cv2.putText(view, "No resume face encoding loaded.", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            draw_fps(view, t0)
            cv2.imshow("Live Face Recognition", view)
            key = cv2.waitKey(1) & 0xFF
            if handle_keypress(key, view, args=args):
                break
            continue

        # Detect face
        rgb_view = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
        face_locations_small = safe_face_locations(rgb_view, prefer_model=prefer_model)
        if not face_locations_small:
            cv2.putText(view, "No face detected – adjust lighting / move closer", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            draw_fps(view, t0)
            cv2.imshow("Live Face Recognition", view)
            key = cv2.waitKey(1) & 0xFF
            if handle_keypress(key, view, args=args):
                break
            last_state = "NoFace"
            live_streak = 0
            match_votes.clear()
            blink_consec = 0; blink_count = 0; yaw_ref = None; yaw_delta = 0.0
            continue

        inv_ratio = 1.0 / ratio
        face_locations = [scale_box(b, inv_ratio) if ratio != 1.0 else b for b in face_locations_small]
        best = pick_best_face(face_locations, w0, h0)
        if not best:
            draw_fps(view, t0)
            cv2.imshow("Live Face Recognition", view)
            key = cv2.waitKey(1) & 0xFF
            if handle_keypress(key, view, args=args):
                break
            live_streak = 0
            match_votes.clear()
            continue

        top, right, bottom, left = best
        fw, fh = right - left, bottom - top

        # Min face size guard
        min_w, min_h = args.min_face
        if fw < min_w or fh < min_h:
            (pt1, pt2) = _scale_box_for_view(best, ratio)
            cv2.rectangle(view, pt1, pt2, (0, 255, 255), 2)
            cv2.putText(view, "Move closer (face too small)",
                        (pt1[0], max(20, pt1[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            draw_fps(view, t0)
            cv2.imshow("Live Face Recognition", view)
            key = cv2.waitKey(1) & 0xFF
            if handle_keypress(key, view, frame=frame, box=best, args=args):
                break
            live_streak = 0
            match_votes.clear()
            continue

        # ---- Liveness (unless disabled) ----
        avg_live = None; live_score = None
        if spoof is not None:
            x1, y1, x2, y2 = left, top, right, bottom
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(w0 - 1, x2); y2 = min(h0 - 1, y2)
            inp = frame if args.liveness_input == "bgr" else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            try:
                _, live_score = spoof.predict_is_live(inp, (x1, y1, x2, y2))  # smooth raw score
            except Exception as e:
                if args.verbose:
                    print(f"[WARN] Liveness predict failed: {e}")
                live_score = 0.0

            live_score = float(live_score)
            live_scores_window.append(live_score)
            avg_live = sum(live_scores_window) / len(live_scores_window)

            # orientation-aware "is live"
            is_live_now = (avg_live >= args.live_th) if (args.live_mode == "higher_is_live") else (avg_live <= args.live_th)
            live_streak = live_streak + 1 if is_live_now else 0

            # require warmup live frames before challenges
            if live_streak < max(1, args.live_warmup):
                (pt1, pt2) = _scale_box_for_view(best, ratio)
                cv2.rectangle(view, pt1, pt2, (0, 165, 255), 2)
                cv2.putText(view, f"Proving live... {live_streak}/{args.live_warmup}  (avg:{avg_live:.2f})",
                            (pt1[0], max(20, pt1[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                draw_fps(view, t0)
                cv2.imshow("Live Face Recognition", view)
                key = cv2.waitKey(1) & 0xFF
                if handle_keypress(key, view, frame=frame, box=best, args=args):
                    break
                last_state = "LiveWarmup"
                match_votes.clear()
                continue

        # ---- Active challenges (blink + head turn) ----
        # Compute landmarks on full frame (for stability)
        landmarks_list = face_recognition.face_landmarks(frame, [best])
        if not landmarks_list:
            draw_fps(view, t0)
            cv2.imshow("Live Face Recognition", view)
            key = cv2.waitKey(1) & 0xFF
            if handle_keypress(key, view, frame=frame, box=best, args=args):
                break
            continue
        lmk = landmarks_list[0]

        # Blink detection (EAR)
        blink_now, ear = detect_blink(lmk)
        if blink_now:
            blink_consec += 1
        else:
            if blink_consec >= 2:  # closed for >= 2 consecutive frames counts as a blink
                blink_count += 1
            blink_consec = 0

        # Yaw change
        yaw = estimate_head_pose_yaw(frame, lmk)
        if yaw is not None:
            if yaw_ref is None:
                yaw_ref = yaw
            yaw_delta = max(yaw_delta, abs(yaw - yaw_ref))

        # Challenge overlay
        ch_overlay = f"blinks:{blink_count}/{args.require_blinks}  yawΔ:{yaw_delta:.1f}/{args.require_yaw:.1f}"
        cv2.putText(view, ch_overlay, (10, view.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        # Must satisfy challenges before recognition
        challenges_ok = (blink_count >= args.require_blinks) and (yaw_delta >= args.require_yaw or args.require_yaw <= 0.0)
        if not challenges_ok:
            (pt1, pt2) = _scale_box_for_view(best, ratio)
            cv2.rectangle(view, pt1, pt2, (255, 140, 0), 2)
            msg = "Do a BLINK and TURN your head" if args.require_blinks > 0 and args.require_yaw > 0 else \
                  ("Blink please" if args.require_blinks > 0 else "Turn head left/right")
            if avg_live is not None:
                msg += f" | live(avg):{avg_live:.2f}"
            cv2.putText(view, msg, (pt1[0], max(20, pt1[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,140,0), 2)
            draw_fps(view, t0)
            cv2.imshow("Live Face Recognition", view)
            key = cv2.waitKey(1) & 0xFF
            if handle_keypress(key, view, frame=frame, box=best, args=args):
                break
            last_state = "Challenge"
            continue

        # ---- Encode & compare (only after live + challenges) ----
        rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_encodings = face_recognition.face_encodings(rgb_full, [best])
        if not face_encodings:
            draw_fps(view, t0)
            cv2.imshow("Live Face Recognition", view)
            key = cv2.waitKey(1) & 0xFF
            if handle_keypress(key, view, frame=frame, box=best, args=args):
                break
            continue
        face_encoding = face_encodings[0]

        distance = face_recognition.face_distance([known_encoding], face_encoding)[0]
        this_frame_match = distance < args.sim_th
        match_votes.append(1 if this_frame_match else 0)
        votes_yes = sum(match_votes)
        accepted = votes_yes >= min(args.accept_need, len(match_votes))

        color = (0, 255, 0) if this_frame_match else (0, 0, 255)
        label = f"{'Match' if this_frame_match else 'No Match'} ({distance:.2f}) votes:{votes_yes}/{len(match_votes)}"
        if avg_live is not None:
            label += f" | live(avg) {avg_live:.2f}"
        xv1, yv1 = int(left * ratio), int(top * ratio)
        xv2, yv2 = int(right * ratio), int(bottom * ratio)
        cv2.rectangle(view, (xv1, yv1), (xv2, yv2), color, 2)
        cv2.putText(view, label, (xv1, max(20, yv1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if accepted and this_frame_match:
            now = time.time()
            if now - last_capture_time > CAPTURE_COOLDOWN:
                ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                out_path = os.path.join(MATCHED_FOLDER, f"match_{ts}.jpg")
                cv2.imwrite(out_path, frame)
                print(f"[📸] Match ACCEPTED and saved: {out_path}")
                last_capture_time = now
                log_row("MatchAccepted", distance, live_score, avg_live,
                        notes=f"votes {votes_yes}/{len(match_votes)} | blinks {blink_count} yawΔ {yaw_delta:.1f}")

        state = "LiveMatch" if this_frame_match else "LiveNoMatch"
        if state != last_state:
            log_row("Match" if this_frame_match else "NoMatch", distance, live_score, avg_live)
        last_state = state

        # HUD + keys
        if avg_live is not None:
            overlay = f"live(avg): {avg_live:.2f} th:{args.live_th:.2f} mode:{'HI' if args.live_mode=='higher_is_live' else 'LO'}"
            cv2.putText(view, overlay, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        draw_fps(view, t0)
        cv2.imshow("Live Face Recognition", view)
        key = cv2.waitKey(1) & 0xFF
        if handle_keypress(key, view, frame=frame, box=best, args=args):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
