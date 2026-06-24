# Emotion Lens

Real-time facial emotion recognition running in your browser. Point your camera at your face and it detects whether you are Happy, Sad, or Surprised — live, with confidence scores and session history.

Built with MediaPipe for face landmark extraction, a Random Forest classifier for prediction, and a Flask + SocketIO backend that streams results to a dark web UI.

---

## How it works

Your browser captures webcam frames and sends them over a WebSocket to the Flask server. The server runs MediaPipe to extract 478 face landmarks (1434 coordinates), feeds them into the trained Random Forest model, and streams the predicted emotion and confidence probabilities back to the browser in real time.

No frame ever gets stored. Everything is processed in memory and discarded.

---

## Project structure

```
Emotion Lens/
├── app.py               Flask + SocketIO server, handles frame inference
├── utils.py             MediaPipe face landmark extraction (cached detector)
├── prepare_data.py      Reads training images, extracts landmarks, saves data.txt
├── train_model.py       Trains Random Forest on data.txt, saves model file
├── templates/
│   └── index.html       Full browser UI — camera feed, confidence bars, history
├── model                Trained classifier (created by train_model.py)
├── data.txt             Extracted landmarks (created by prepare_data.py)
└── face_landmarker.task MediaPipe model file (auto-downloaded on first run)
```

---

## Training data layout

Your images must be organised into subfolders by emotion name under a `data/` directory:

```
data/
├── HAPPY/
│   ├── img1.jpg
│   └── img2.jpg
├── SAD/
│   └── ...
└── SURPRISED/
    └── ...
```

Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`

The folder names become the emotion labels. They are sorted alphabetically and assigned indices 0, 1, 2 — so the order must stay consistent between `prepare_data.py` and the `EMOTIONS` list in `app.py`.

---

## Adding more emotions

1. Add a new subfolder under `data/` — e.g. `data/ANGRY/`
2. Add `'ANGRY'` to the `EMOTIONS` list in `app.py` (keep alphabetical order to match how `prepare_data.py` sorts folders)
3. Add an entry in the `EMOTION_CONFIG` object in `index.html` with an emoji and a hex color
4. Delete the old `data.txt` and retrain from scratch

---

## Notes

- The `face_landmarker.task` file (~4 MB) is downloaded automatically the first time you run any script. You need internet access once for this.
- If you already have a `data.txt` from an older version of this project, delete it before rerunning `prepare_data.py` — the old format used 1404 features (468 landmarks), the current MediaPipe version produces 1434 (478 landmarks) and they are incompatible.
- Model accuracy depends heavily on dataset size and balance. Aim for a similar number of images per emotion class.
- The web UI works on any device on your local network — open `http://<your-machine-ip>:5000` from a phone or another computer.

---

## Running

**Step 1 — Install dependencies**

```bash
pip install flask flask-socketio mediapipe opencv-python scikit-learn numpy
```

**Step 2 — Extract landmarks from your training images**

```bash
python prepare_data.py
```

This reads every image from `data/`, runs MediaPipe on each one, and writes the landmark coordinates plus emotion labels to `data.txt`. Images where no face is detected are skipped automatically.

**Step 3 — Train the model**

```bash
python train_model.py
```

Trains a Random Forest classifier on `data.txt` and saves the model to `./model`. Prints accuracy, per-class precision/recall, and a labelled confusion matrix when done.

**Step 4 — Start the web app**

```bash
python app.py
```

Open `http://localhost:5000` in your browser, click Start Camera, and allow camera access. The emotion detection starts immediately.