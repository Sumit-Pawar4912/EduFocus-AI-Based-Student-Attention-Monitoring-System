# EduFocus — Smart Student Attention Tracking System
## Complete Web Application

---

## 📁 Folder Structure

```
EduFocus/
├── app.py                   ← Main Flask backend (run this)
├── requirements.txt         ← Python dependencies
├── README.md
├── models/                  ← PUT YOUR MODEL FILES HERE
│   ├── edufocus_yolov8s_best.pt
│   ├── edufocus_mlp.pth
│   ├── edufocus_lstm.pth
│   ├── mlp_scaler.pkl
│   ├── mlp_features.pkl
│   ├── lstm_scaler.pkl
│   ├── lstm_features.pkl
│   └── lstm_label_map.pkl
├── templates/
│   ├── home.html            ← Landing page
│   ├── login.html           ← Teacher login
│   ├── signup.html          ← Teacher registration
│   ├── dashboard.html       ← Main dashboard
│   ├── monitor.html         ← Live monitoring page
│   └── profile.html         ← Profile settings
├── static/
│   ├── css/
│   ├── js/
│   └── img/
├── uploads/                 ← Uploaded videos stored here
└── reports/                 ← Generated reports saved here
```

---

## 🚀 Setup & Run

### Step 1 — Copy model files
Copy all your trained model files into the `models/` folder:
```
edufocus_yolov8s_best.pt
edufocus_mlp.pth
edufocus_lstm.pth
mlp_scaler.pkl
mlp_features.pkl
lstm_scaler.pkl
lstm_features.pkl
lstm_label_map.pkl
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Run
```bash
python app.py
```

### Step 4 — Open in Chrome
```
http://localhost:5000
```

---

## 📱 Pages

| Page | URL | Description |
|------|-----|-------------|
| Home | `/` | Landing page with project info |
| Sign Up | `/signup` | Create teacher account |
| Login | `/login` | Teacher login |
| Dashboard | `/dashboard` | Overview + recent sessions |
| Monitor | `/monitor` | Live monitoring with video |
| Profile | `/profile` | Edit account settings |

---

## 🎯 How to Monitor

### Webcam:
1. Go to `/monitor`
2. Select **Webcam** tab
3. Enter subject name
4. Press **▶ Start**

### Video File:
1. Go to `/monitor`
2. Select **Video File** tab
3. Click **Upload Video** or paste full path
4. Press **▶ Start**

### Monitoring Dashboard shows:
- Live annotated video with student bounding boxes
- Per-student ID, status label (Focused/Distracted/Sleepy), score bar
- Real-time engagement stats
- Score trend chart
- Per-student score table
- Live alert feed
- Report generation

---

## 📊 Generate Report
1. Start a monitoring session
2. Click **📄 Report** button in top bar
3. View session statistics
4. Click **Download JSON** to save the report

---

## ⚙️ System Requirements
- Python 3.10+
- NVIDIA GPU (CUDA) recommended
- 6GB+ GPU VRAM for full model pipeline
- Chrome or Edge browser (recommended)

---

## 🧠 AI Pipeline
```
CCTV / Video → YOLOv8s (Detection) → DeepSORT (Tracking)
→ MLP (Behavioral features) + LSTM (Drowsiness detection)
→ Attention Fusion Engine → Score 0-100 + Label
→ Live Dashboard
```

### Why models may show wrong results:
1. **Models not loaded** → Check models/ folder, restart server
2. **LSTM needs 30 frames** → Scores stabilize after 1.5 seconds per student
3. **MLP face-area gate** → Students far from camera use LSTM only
4. **Phone detection weak** → GESCAM class imbalance (known limitation)

---

Built by: Vishal Kimbahune · Sumit Pawar · Khushal Jadhav · Gaurav Shinde
