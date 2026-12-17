# Face Recognizer

Real-time face recognition with automatic attendance, in two versions: a Python desktop app and a mobile web app.

**Live demo (mobile web app):** https://tapu-eee.github.io/face-recognizer/

## How it works

1. **Detect:** find each face in the frame
2. **Align:** straighten the face using 5 facial landmarks
3. **Embed:** turn the face into a vector of 128 numbers (a "face embedding")
4. **Match:** compare it with registered people; close enough means the same person

## Mobile web app (`index.html`)

Runs in the phone's browser with [face-api.js](https://github.com/vladmandic/face-api) (TensorFlow.js).

- Live camera recognition (front and back camera) or photos
- Register a person from 5 live captures or photos
- Automatic attendance (once per person per day), copy as CSV
- Backup / import of registered people
- All data stays in the browser on the device; nothing is uploaded

## Desktop app (`face_app.py`)

A Tkinter GUI using OpenCV's YuNet face detector and SFace recognizer.

```
pip install opencv-python numpy
python face_app.py
```

- Live webcam recognition with an adjustable match threshold
- Register people with auto-capture
- Attendance saved to `attendance.csv`
- Auto-snapshot of unknown faces to `snapshots/auto/`
- Model files download automatically on first run (~40 MB)

`face_recognizer.py` is the simpler command-line version:

```
python face_recognizer.py register YourName
python face_recognizer.py run
```

Both desktop programs share the same `faces_db.pkl` database, which stores face embeddings only, not photos.

---

Made by Tahmidul Huq Tapu, EEE, RUET · [tahmidulhuqtapu.blog](https://tahmidulhuqtapu.blog)
