"""
EduFocus — Updated Processing Loop Section
============================================
PASTE THIS into your main.py / app.py

Replace everything from "# ── Open capture" to "cap.release()"
with the code below. Only the feature extraction section changes.
Everything else (YOLO, tracking, drawing, stats) stays the same.
"""

# ════════════════════════════════════════════════════════════════
#  ADD THIS to your imports section at the top of main.py
# ════════════════════════════════════════════════════════════════
"""
from mediapipe_features import (
    create_face_mesh,
    build_features,
    draw_face_debug
)
"""

# ════════════════════════════════════════════════════════════════
#  ADD THIS inside load_all_models() after LSTM loads
# ════════════════════════════════════════════════════════════════
"""
    # ── MediaPipe ──────────────────────────────────────────────
    global face_mesh
    try:
        face_mesh = create_face_mesh()
        print("      ✅ MediaPipe FaceMesh ready")
    except Exception as e:
        face_mesh = None
        print(f"      ⚠️  MediaPipe not available: {e}")
        print("         Install: pip install mediapipe")
        print("         Running without real EAR/MAR (degraded accuracy)")
"""

# ════════════════════════════════════════════════════════════════
#  REPLACE this section inside processing_loop()
#  Find the block that starts "# ── Per-student inference ──"
#  and replace everything inside the   for t in tracks:  loop
# ════════════════════════════════════════════════════════════════

UPDATED_PER_STUDENT_LOOP = '''

        for t in tracks:
            tid  = t["id"]
            x1, y1, x2, y2 = t["x1"], t["y1"], t["x2"], t["y2"]
            fw, fh = x2-x1, y2-y1
            if fw < 12 or fh < 12:
                continue

            # ── Phone proximity check ─────────────────────────
            pn = False; px=py=pw=ph=pc=0
            cx_t = (x1+x2)/2.0; cy_t = (y1+y2)/2.0
            for (phx1,phy1,phx2,phy2,phc) in phones:
                if np.hypot((phx1+phx2)/2-cx_t,
                            (phy1+phy2)/2-cy_t) < max(fw,fh)*1.5:
                    pn=True; px,py=phx1,phy1
                    pw=phx2-phx1; ph=phy2-phy1; pc=phc; break

            # ════════════════════════════════════════════════════
            #  NEW: Use MediaPipe for CORRECT feature extraction
            #  This fixes the domain gap WITHOUT retraining
            # ════════════════════════════════════════════════════
            if models_loaded:
                mlp_feat, lstm_feat, ear, mar, yaw, pitch, pose_str, lm_ok = \
                    build_features(
                        frame  = frame,
                        x1=x1, y1=y1, x2=x2, y2=y2,
                        face_mesh   = face_mesh,      # None = fallback
                        phone_near  = pn,
                        phone_x=px, phone_y=py,
                        phone_w=pw, phone_h=ph,
                        phone_conf  = pc,
                        mlp_feature_names  = mlp_features,
                        lstm_feature_names = lstm_features,
                    )

                # MLP inference
                mp_pred, mp_conf = run_mlp(mlp_feat)

                # LSTM inference
                buffers[tid].append(lstm_feat)
                if frame_no % LSTM_EVERY == 0 or tid not in lstm_cache:
                    lstm_cache[tid] = run_lstm(buffers[tid])
                ll, lc = lstm_cache[tid]

                # Attention Fusion Engine
                label, att = fuse(
                    mp_pred, mp_conf,
                    ll, lc,
                    pn, pose_str, ear, fw, fh, W, H)

                # Debug print (first few frames)
                if frame_no <= 10 or frame_no % 90 == 0:
                    src = "MediaPipe" if lm_ok else "fallback"
                    print(f"  [ID:{tid} #{frame_no}] "
                          f"EAR={ear:.3f}({src}) MAR={mar:.3f} "
                          f"pose={pose_str}(yaw={yaw:.0f}) "
                          f"mlp=({mp_pred},{mp_conf:.2f}) "
                          f"lstm=({ll},{lc:.2f}) phone={pn} "
                          f"→ {label}({att})")

            else:
                # Demo mode
                label, att = "Focused", 70
                ear, mar = 0.30, 0.20
                ll, lm_ok = "N", False
                pose_str = "forward"

            # ── Counts + history ────────────────────────────────
            counts[label] += 1
            frame_scores.append(att)
            track_hist[tid].append(att)
            avg_t = round(float(np.mean(track_hist[tid])), 1)

            # ── Draw ────────────────────────────────────────────
            draw_detection(frame, x1, y1, x2, y2, label, tid, att, ear)

            # Optional: show EAR/MAR debug overlay
            # draw_face_debug(frame, x1,y1,x2,y2,
            #                 ear, mar, yaw, pitch, pose_str, lm_ok)

            if pn:
                cv2.rectangle(frame,(px,py),(px+pw,py+ph),(60,76,231),2)
                cv2.putText(frame,"phone",(px,max(py-3,12)),
                            cv2.FONT_HERSHEY_SIMPLEX,0.38,(255,255,255),1)

            students_out.append({
                "id":tid, "status":label,
                "score":att, "avg_score":avg_t,
                "frames":len(track_hist[tid]),
                "lstm":str(ll), "ear":round(ear,3),
                "landmarks": lm_ok,
            })
'''

# ════════════════════════════════════════════════════════════════
#  ALSO UPDATE fuse() — the attention fusion function
#  Current version trusts MLP too much on wrong EAR values
#  This version is calibrated for real EAR from MediaPipe
# ════════════════════════════════════════════════════════════════

def fuse_v2(mlp_pred, mlp_conf, lstm_lbl, lstm_conf,
            phone_near, pose_str, ear, fw, fh, W, H):
    """
    Updated Attention Fusion Engine for real MediaPipe features.

    Key differences from old fuse():
    - EAR thresholds now correct (0.20/0.25 for real MediaPipe EAR)
    - Pose uses real head angles — "forward" means genuinely forward
    - MLP confidence thresholds adjusted for real feature distributions
    - Face area gate kept but lowered threshold
    """
    score    = 0
    face_pct = (fw * fh) / max(W * H, 1) * 100
    reliable = face_pct > 0.3   # lower — CCTV faces are small

    # ── MLP signal ────────────────────────────────────────────────
    if reliable:
        if   mlp_pred == 0 and mlp_conf > 0.55:   score += 2   # attentive
        elif mlp_pred == 1 and mlp_conf > 0.70:   score -= 2   # confident inattentive
        elif mlp_pred == 1 and mlp_conf > 0.55:   score -= 1   # mild inattentive

    # ── LSTM signal (real EAR → meaningful predictions) ───────────
    lbl = str(lstm_lbl).upper().strip()
    if   lbl in ("H", "HIGH"):                    score += 2   # high alert
    elif lbl in ("M", "MED", "MEDIUM"):           score += 1   # medium
    elif lbl in ("N", "NORMAL", "NEUTRAL", "0"):  score += 0   # neutral
    elif lbl in ("L", "LOW", "DROWSY"):           score -= 2   # drowsy

    # ── Real EAR thresholds (MediaPipe range 0.15–0.45) ──────────
    if   ear < 0.18:   score -= 3   # eyes nearly closed = very drowsy
    elif ear < 0.22:   score -= 2   # drowsy
    elif ear < 0.26:   score -= 1   # slightly drowsy
    # ear >= 0.26 = awake — no penalty

    # ── Contextual signals ────────────────────────────────────────
    if phone_near:                                  score -= 3

    # Pose from real head angles (not face position in frame)
    if pose_str == "down" and reliable:             score -= 1
    if pose_str in ("left","right") and reliable:   score -= 1

    # ── Decision ──────────────────────────────────────────────────
    if   score >= 1:   label = "Focused"
    elif score >= -2:  label = "Distracted"
    else:              label = "Sleepy"

    # ── Attention score 0–100 ─────────────────────────────────────
    # score range: roughly -8 to +4
    att = int(max(0, min(100, 50 + score * 10)))

    return label, att


# ════════════════════════════════════════════════════════════════
#  COMPLETE INTEGRATION CHECKLIST
# ════════════════════════════════════════════════════════════════
"""
Step 1 — Install
  pip install mediapipe

Step 2 — Copy file
  Copy mediapipe_features.py to your backend/ folder

Step 3 — Update imports in main.py
  Add at top:
    from mediapipe_features import create_face_mesh, build_features, draw_face_debug

Step 4 — Add global face_mesh variable
  After your other globals:
    face_mesh = None

Step 5 — Initialize in load_all_models()
  After LSTM loads:
    face_mesh = create_face_mesh()

Step 6 — Replace per-student loop
  Replace your feature extraction block with UPDATED_PER_STUDENT_LOOP above

Step 7 — Replace fuse() with fuse_v2()
  The new version uses correct EAR thresholds for real MediaPipe values

Step 8 — Test
  python main.py
  Visit: http://localhost:8000/api/debug/test
  Check terminal: EAR should be 0.15–0.45 not 200–400

EXPECTED RESULTS AFTER FIX:
  - Focused students show 75–90% attention score
  - Drowsy students correctly labeled Sleepy (EAR < 0.22)
  - Phone users correctly labeled Distracted
  - Students looking at board labeled Focused
  - No more "everyone is Distracted because they sit on left side"
"""


if __name__ == "__main__":
    print("Integration guide printed above.")
    print("Run:  python mediapipe_features.py  to self-test")