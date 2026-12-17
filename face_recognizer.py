"""
Face Recognizer - OpenCV (YuNet detector + SFace recognizer)

Install:   pip install opencv-python numpy
Usage:
  python face_recognizer.py register Tapu   # webcam diye chhobi tule naam register
  python face_recognizer.py run             # live recognition
  python face_recognizer.py list            # ke ke registered ache
  python face_recognizer.py delete Tapu     # kauke database theke baad

Model file duto prothombar chalanor somoy nije theke download hobe (~40 MB).
"""
import os
import pickle
import sys
import urllib.request

import cv2
import numpy as np

DET_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
           "face_detection_yunet/face_detection_yunet_2023mar.onnx")
REC_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
           "face_recognition_sface/face_recognition_sface_2021dec.onnx")
DET_PATH = "face_detection_yunet_2023mar.onnx"
REC_PATH = "face_recognition_sface_2021dec.onnx"
DB_PATH = "faces_db.pkl"

THRESHOLD = 0.363   # cosine similarity er threshold (SFace er recommended maan)
SAMPLES = 5         # register er somoy koyta chhobi nebe
CAMERA = 0          # webcam index; external camera hole 1 dao


# ---------- Model ----------
def ensure_models():
    for url, path in [(DET_URL, DET_PATH), (REC_URL, REC_PATH)]:
        if not os.path.exists(path):
            print(f"Downloading {path} ...")
            urllib.request.urlretrieve(url, path)


def load_models():
    ensure_models()
    detector = cv2.FaceDetectorYN.create(DET_PATH, "", (320, 320), 0.9, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(REC_PATH, "")
    return detector, recognizer


def detect_faces(detector, frame):
    """Step 1: Detection - protiti mukher box + 5 ta landmark."""
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame)
    return faces if faces is not None else []


def get_embedding(recognizer, frame, face):
    """Step 2+3: Alignment + 128-d embedding."""
    aligned = recognizer.alignCrop(frame, face)
    return recognizer.feature(aligned).copy()


# ---------- Database ----------
def load_db():
    if os.path.exists(DB_PATH):
        with open(DB_PATH, "rb") as f:
            return pickle.load(f)
    return {}


def save_db(db):
    with open(DB_PATH, "wb") as f:
        pickle.dump(db, f)


def identify(recognizer, feat, db):
    """Step 4: Matching - database er shobar sathe cosine similarity."""
    best_name, best_score = "Unknown", 0.0
    for name, feats in db.items():
        for known in feats:
            score = recognizer.match(feat, known, cv2.FaceRecognizerSF_FR_COSINE)
            if score > best_score:
                best_name, best_score = name, score
    if best_score < THRESHOLD:
        return "Unknown", best_score
    return best_name, best_score


def draw_box(img, face, color, label=None):
    x, y, w, h = face[:4].astype(int)
    cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
    for i in range(5):  # landmarks: 2 chokh, nak, thot er 2 kona
        cv2.circle(img, (int(face[4 + 2 * i]), int(face[5 + 2 * i])), 2, (255, 255, 0), -1)
    if label:
        cv2.putText(img, label, (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


# ---------- Commands ----------
def register(name):
    detector, recognizer = load_models()
    db = load_db()
    cap = cv2.VideoCapture(CAMERA)
    feats = []
    print("SPACE = capture, Q = quit. Ektu ektu matha ghuriye alada angle e chhobi nao.")

    while len(feats) < SAMPLES:
        ok, frame = cap.read()
        if not ok:
            print("Camera theke frame pacchi na.")
            break
        faces = detect_faces(detector, frame)
        disp = frame.copy()
        for f in faces:
            draw_box(disp, f, (0, 255, 0))
        cv2.putText(disp, f"{name}: {len(feats)}/{SAMPLES}  SPACE=capture  Q=quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Register", disp)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == 32:  # SPACE
            if len(faces) != 1:
                print("Frame e thik ekta mukh thakte hobe.")
                continue
            feats.append(get_embedding(recognizer, frame, faces[0]))
            print(f"Captured {len(feats)}/{SAMPLES}")

    cap.release()
    cv2.destroyAllWindows()
    if feats:
        db.setdefault(name, []).extend(feats)
        save_db(db)
        print(f"'{name}' registered ({len(db[name])} ta sample).")


def run():
    detector, recognizer = load_models()
    db = load_db()
    if not db:
        print("Keu registered nei. Age chalao: python face_recognizer.py register YourName")
        return
    print("Registered:", ", ".join(db.keys()), "| Q = quit")
    cap = cv2.VideoCapture(CAMERA)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera theke frame pacchi na.")
            break
        for face in detect_faces(detector, frame):
            name, score = identify(recognizer, get_embedding(recognizer, frame, face), db)
            color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
            draw_box(frame, face, color, f"{name} ({score:.2f})")
        cv2.imshow("Face Recognizer", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def list_people():
    db = load_db()
    if not db:
        print("Database khali.")
    for name, feats in db.items():
        print(f"- {name}: {len(feats)} samples")


def delete(name):
    db = load_db()
    if db.pop(name, None) is not None:
        save_db(db)
        print(f"'{name}' muchhe fela holo.")
    else:
        print(f"'{name}' database e nei.")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "register":
        register(sys.argv[2])
    elif len(sys.argv) >= 2 and sys.argv[1] == "run":
        run()
    elif len(sys.argv) >= 2 and sys.argv[1] == "list":
        list_people()
    elif len(sys.argv) >= 3 and sys.argv[1] == "delete":
        delete(sys.argv[2])
    else:
        print(__doc__)
