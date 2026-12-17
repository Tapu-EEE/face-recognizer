"""
Face Recognizer App - Tkinter GUI (OpenCV YuNet + SFace)

Run:  python face_app.py
Needs only: opencv-python, numpy  (Tkinter comes with Python)

Uses the same faces_db.pkl and model files as face_recognizer.py,
so people registered earlier are kept.
"""
import csv
import datetime
import os
import pickle
import re
import threading
import time
import tkinter as tk
import urllib.request
from tkinter import messagebox, ttk

import cv2
import numpy as np

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_BASE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
DET_FILE = "face_detection_yunet_2023mar.onnx"
REC_FILE = "face_recognition_sface_2021dec.onnx"
DET_URL = MODEL_BASE + "face_detection_yunet/" + DET_FILE
REC_URL = MODEL_BASE + "face_recognition_sface/" + REC_FILE
DET_PATH = os.path.join(BASE, DET_FILE)
REC_PATH = os.path.join(BASE, REC_FILE)
DB_PATH = os.path.join(BASE, "faces_db.pkl")
ATT_PATH = os.path.join(BASE, "attendance.csv")

SAMPLES = 5
VIEW_W, VIEW_H = 640, 480
GREEN, RED, YELLOW, CYAN = (0, 200, 0), (0, 0, 255), (0, 220, 255), (255, 255, 0)


# ====================== Engine ======================
class Engine:
    def __init__(self):
        for url, path in [(DET_URL, DET_PATH), (REC_URL, REC_PATH)]:
            if not os.path.exists(path):
                urllib.request.urlretrieve(url, path + ".part")
                os.replace(path + ".part", path)
        self.detector = cv2.FaceDetectorYN.create(DET_PATH, "", (320, 320), 0.9, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(REC_PATH, "")
        self.db = self.load_db()

    # detection + alignment + embedding
    def detect(self, frame):
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)
        return faces if faces is not None else []

    def embed(self, frame, face):
        return self.recognizer.feature(self.recognizer.alignCrop(frame, face)).copy()

    def identify(self, feat, threshold):
        best_name, best = "Unknown", 0.0
        for name, feats in self.db.items():
            for known in feats:
                s = self.recognizer.match(feat, known, cv2.FaceRecognizerSF_FR_COSINE)
                if s > best:
                    best_name, best = name, s
        return (best_name if best >= threshold else "Unknown"), best

    # database
    @staticmethod
    def load_db():
        if os.path.exists(DB_PATH):
            with open(DB_PATH, "rb") as f:
                return pickle.load(f)
        return {}

    def save_db(self):
        with open(DB_PATH, "wb") as f:
            pickle.dump(self.db, f)


# ====================== Attendance ======================
class Attendance:
    FIELDS = ["Name", "Date", "Time"]

    def __init__(self):
        self.rows = []
        if os.path.exists(ATT_PATH):
            with open(ATT_PATH, newline="", encoding="utf-8") as f:
                self.rows = list(csv.DictReader(f))

    def today(self):
        return datetime.date.today().isoformat()

    def marked_today(self, name):
        d = self.today()
        return any(r["Name"] == name and r["Date"] == d for r in self.rows)

    def mark(self, name):
        """Ekjon ke din e ekbar e mark kora hoy. True = notun entry."""
        if self.marked_today(name):
            return False
        row = {"Name": name, "Date": self.today(),
               "Time": datetime.datetime.now().strftime("%H:%M:%S")}
        new_file = not os.path.exists(ATT_PATH)
        with open(ATT_PATH, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            if new_file:
                w.writeheader()
            w.writerow(row)
        self.rows.append(row)
        return True

    def clear_today(self):
        d = self.today()
        self.rows = [r for r in self.rows if r["Date"] != d]
        with open(ATT_PATH, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            w.writeheader()
            w.writerows(self.rows)


# ====================== GUI ======================
def frame_to_photo(frame):
    """BGR numpy frame -> Tk PhotoImage (PPM, kono extra library lage na)."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    data = f"P6 {w} {h} 255 ".encode() + rgb.tobytes()
    return tk.PhotoImage(data=data, format="PPM")


def draw_face(img, face, color, label=None):
    x, y, w, h = face[:4].astype(int)
    cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
    for i in range(5):
        cv2.circle(img, (int(face[4 + 2 * i]), int(face[5 + 2 * i])), 2, CYAN, -1)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(y - 8, th + 8)
        cv2.rectangle(img, (x, ty - th - 6), (x + tw + 6, ty + 4), color, -1)
        cv2.putText(img, label, (x + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Face Recognizer")
        self.minsize(1040, 600)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.engine = None
        self.att = Attendance()
        self.cap = None
        self.mode = "recognize"          # or "register"
        self.reg_name = ""
        self.reg_feats = []
        self.last_capture = 0.0
        self.last_frame = None
        self.last_faces = []
        self.capture_requested = False
        self.photo = None
        self.fps_t, self.fps_n, self.fps = time.time(), 0, 0.0
        self.seen_now = set()

        self.threshold = tk.DoubleVar(value=0.363)
        self.cam_index = tk.IntVar(value=0)
        self.mirror = tk.BooleanVar(value=True)
        self.attendance_on = tk.BooleanVar(value=True)
        self.auto_capture = tk.BooleanVar(value=True)
        self.auto_snap = tk.BooleanVar(value=True)
        self.snap_cooldown = tk.IntVar(value=10)   # seconds between auto snapshots of unknown faces
        self.last_snap = 0.0
        self.status = tk.StringVar(value="Loading models... (first time downloads ~40 MB)")

        self.build_ui()
        self.bind("<space>", lambda e: self.request_capture())
        threading.Thread(target=self.load_engine, daemon=True).start()

    # ---------- layout ----------
    def build_ui(self):
        style = ttk.Style(self)
        try:
            style.theme_use("vista" if os.name == "nt" else "clam")
        except tk.TclError:
            pass
        style.configure("Big.TButton", padding=6)
        style.configure("Title.TLabel", font=("Segoe UI", 11, "bold"))

        main = ttk.Frame(self, padding=8)
        main.pack(fill="both", expand=True)

        # left: video
        left = ttk.Frame(main)
        left.pack(side="left", fill="both")
        # fixed-size box in pixels; the label fills it
        holder = tk.Frame(left, bg="#111", width=VIEW_W, height=VIEW_H)
        holder.pack()
        holder.pack_propagate(False)
        self.video = tk.Label(holder, bg="#111",
                              text="Camera off\n\nPress 'Start camera' below", fg="#aaa",
                              font=("Segoe UI", 14))
        self.video.pack(fill="both", expand=True)

        bar = ttk.Frame(left, padding=(0, 6))
        bar.pack(fill="x")
        self.cam_btn = ttk.Button(bar, text="▶ Start camera", style="Big.TButton",
                                  command=self.toggle_camera, state="disabled")
        self.cam_btn.pack(side="left")
        ttk.Label(bar, text="  Camera #").pack(side="left")
        ttk.Spinbox(bar, from_=0, to=5, width=3, textvariable=self.cam_index).pack(side="left")
        ttk.Checkbutton(bar, text="Mirror", variable=self.mirror).pack(side="left", padx=10)
        ttk.Button(bar, text="📷 Snapshot", command=self.snapshot).pack(side="right")

        # right: tabs
        self.tabs = ttk.Notebook(main)
        self.tabs.pack(side="left", fill="both", expand=True, padx=(10, 0))
        self.build_recognize_tab()
        self.build_register_tab()
        self.build_people_tab()
        self.build_attendance_tab()

        ttk.Label(self, textvariable=self.status, relief="sunken",
                  anchor="w", padding=(8, 3)).pack(fill="x", side="bottom")

    def build_recognize_tab(self):
        t = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(t, text="  Recognize  ")
        ttk.Label(t, text="Live recognition", style="Title.TLabel").pack(anchor="w")
        ttk.Label(t, text="Green box = known person, red = Unknown.\n"
                          "Number in brackets = match score (higher = surer).",
                  foreground="#555").pack(anchor="w", pady=(2, 12))

        ttk.Label(t, text="Match threshold").pack(anchor="w")
        row = ttk.Frame(t)
        row.pack(fill="x")
        ttk.Scale(row, from_=0.20, to=0.70, variable=self.threshold,
                  command=lambda v: self.thr_lbl.config(text=f"{float(v):.2f}")).pack(
            side="left", fill="x", expand=True)
        self.thr_lbl = ttk.Label(row, text=f"{self.threshold.get():.2f}", width=5)
        self.thr_lbl.pack(side="left")
        ttk.Label(t, text="Wrong person recognised → raise it.\n"
                          "Not recognising you → lower it.",
                  foreground="#555").pack(anchor="w", pady=(0, 12))

        ttk.Checkbutton(t, text="Mark attendance automatically",
                        variable=self.attendance_on).pack(anchor="w", pady=(0, 12))

        snap = ttk.LabelFrame(t, text=" Auto snapshot (Unknown faces) ", padding=8)
        snap.pack(fill="x", pady=(0, 12))
        ttk.Checkbutton(snap, text="Save a photo when an Unknown face appears",
                        variable=self.auto_snap).pack(anchor="w")
        r1 = ttk.Frame(snap)
        r1.pack(fill="x", pady=(4, 0))
        ttk.Label(r1, text="At most one photo every").pack(side="left")
        ttk.Spinbox(r1, from_=1, to=3600, width=5, textvariable=self.snap_cooldown).pack(side="left", padx=4)
        ttk.Label(r1, text="sec").pack(side="left")
        ttk.Button(snap, text="Open snapshots folder", command=self.open_snaps).pack(anchor="w", pady=(6, 0))

        ttk.Label(t, text="In front of camera now:", style="Title.TLabel").pack(anchor="w")
        self.now_list = tk.Listbox(t, height=8, font=("Segoe UI", 11), activestyle="none")
        self.now_list.pack(fill="both", expand=True, pady=4)

    def build_register_tab(self):
        t = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(t, text="  Register  ")
        ttk.Label(t, text="Add a new person", style="Title.TLabel").pack(anchor="w")
        ttk.Label(t, text="Name (English letters only):").pack(anchor="w", pady=(10, 2))
        self.name_entry = ttk.Entry(t, font=("Segoe UI", 11))
        self.name_entry.pack(fill="x")

        ttk.Checkbutton(t, text="Auto-capture (takes a photo every ~1 s)",
                        variable=self.auto_capture).pack(anchor="w", pady=8)

        self.reg_start_btn = ttk.Button(t, text="Start registration", style="Big.TButton",
                                        command=self.start_register)
        self.reg_start_btn.pack(fill="x")
        self.capture_btn = ttk.Button(t, text="📸 Capture  (Space)", style="Big.TButton",
                                      command=self.request_capture, state="disabled")
        self.capture_btn.pack(fill="x", pady=4)
        self.cancel_btn = ttk.Button(t, text="Cancel", command=self.cancel_register,
                                     state="disabled")
        self.cancel_btn.pack(fill="x")

        self.progress = ttk.Progressbar(t, maximum=SAMPLES)
        self.progress.pack(fill="x", pady=(14, 2))
        self.reg_info = ttk.Label(t, text=f"0 / {SAMPLES}")
        self.reg_info.pack(anchor="w")
        ttk.Label(t, text="\nTips:\n• Only one face in the frame\n• Good, even light\n"
                          "• Turn your head slightly between photos\n"
                          "• Registering an existing name adds more samples",
                  foreground="#555", justify="left").pack(anchor="w")

    def build_people_tab(self):
        t = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(t, text="  People  ")
        ttk.Label(t, text="Registered people", style="Title.TLabel").pack(anchor="w")
        self.people = ttk.Treeview(t, columns=("name", "samples"), show="headings", height=12)
        self.people.heading("name", text="Name")
        self.people.heading("samples", text="Samples")
        self.people.column("samples", width=80, anchor="center")
        self.people.pack(fill="both", expand=True, pady=6)
        row = ttk.Frame(t)
        row.pack(fill="x")
        ttk.Button(row, text="Add more samples", command=self.add_samples).pack(side="left")
        ttk.Button(row, text="🗑 Delete", command=self.delete_person).pack(side="right")

    def build_attendance_tab(self):
        t = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(t, text="  Attendance  ")
        ttk.Label(t, text="Attendance log", style="Title.TLabel").pack(anchor="w")
        self.show_all = tk.BooleanVar(value=False)
        ttk.Checkbutton(t, text="Show all days (otherwise today only)",
                        variable=self.show_all, command=self.refresh_attendance).pack(anchor="w")
        self.att_tree = ttk.Treeview(t, columns=Attendance.FIELDS, show="headings", height=12)
        for c in Attendance.FIELDS:
            self.att_tree.heading(c, text=c)
            self.att_tree.column(c, width=100, anchor="center")
        self.att_tree.pack(fill="both", expand=True, pady=6)
        row = ttk.Frame(t)
        row.pack(fill="x")
        ttk.Button(row, text="Open CSV file", command=self.open_csv).pack(side="left")
        ttk.Button(row, text="Clear today", command=self.clear_today).pack(side="right")

    # ---------- engine ----------
    def load_engine(self):
        try:
            engine = Engine()
            self.after(0, self.on_engine_ready, engine)
        except Exception as e:
            self.after(0, lambda: (self.status.set("Model load failed"),
                                   messagebox.showerror("Error", f"Could not load models:\n{e}\n\n"
                                                        "Check your internet connection and restart.")))

    def on_engine_ready(self, engine):
        self.engine = engine
        self.cam_btn.config(state="normal")
        self.status.set(f"Ready. {len(engine.db)} people registered. Press 'Start camera'.")
        self.refresh_people()
        self.refresh_attendance()

    # ---------- camera ----------
    def toggle_camera(self):
        if self.cap:
            self.stop_camera()
            return
        idx = self.cam_index.get()
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            messagebox.showerror("Camera", f"Could not open camera #{idx}.\n"
                                 "Close Zoom/Meet/other camera apps or try another number.")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap = cap
        self.cam_btn.config(text="■ Stop camera")
        self.loop()

    def stop_camera(self):
        if self.cap:
            self.cap.release()
        self.cap = None
        self.cam_btn.config(text="▶ Start camera")
        self.video.config(image="", text="Camera off")
        self.photo = None
        if self.mode == "register":
            self.cancel_register()

    def loop(self):
        if not self.cap:
            return
        ok, frame = self.cap.read()
        if not ok:
            self.status.set("Camera stopped giving frames.")
            self.stop_camera()
            return
        if self.mirror.get():
            frame = cv2.flip(frame, 1)
        faces = self.engine.detect(frame)
        self.last_frame, self.last_faces = frame, faces
        disp = frame.copy()

        if self.mode == "register":
            self.handle_register(disp, faces)
        else:
            self.handle_recognize(disp, faces)

        # fit to view
        h, w = disp.shape[:2]
        scale = min(VIEW_W / w, VIEW_H / h)
        if scale != 1:
            disp = cv2.resize(disp, (int(w * scale), int(h * scale)))
        self.photo = frame_to_photo(disp)
        self.video.config(image=self.photo, text="")

        self.fps_n += 1
        if time.time() - self.fps_t >= 1:
            self.fps = self.fps_n / (time.time() - self.fps_t)
            self.fps_t, self.fps_n = time.time(), 0
            mode = "REGISTER: " + self.reg_name if self.mode == "register" else "Recognize"
            self.status.set(f"{mode}  |  Faces: {len(faces)}  |  FPS: {self.fps:.1f}  |  "
                            f"People: {len(self.engine.db)}")
        self.after(10, self.loop)

    def handle_recognize(self, disp, faces):
        seen = set()
        thr = self.threshold.get()
        unknown = False
        for f in faces:
            name, score = self.engine.identify(self.engine.embed(self.last_frame, f), thr)
            draw_face(disp, f, GREEN if name != "Unknown" else RED, f"{name} ({score:.2f})")
            seen.add(name)
            if name == "Unknown":
                unknown = True
            if name != "Unknown" and self.attendance_on.get() and self.att.mark(name):
                self.refresh_attendance()
                self.status.set(f"✔ Attendance marked: {name}")
        if unknown and self.snap_due():
            self.save_auto_snap(disp)
        if seen != self.seen_now:
            self.seen_now = seen
            self.now_list.delete(0, "end")
            for n in sorted(seen):
                mark = "  ✔" if n != "Unknown" and self.att.marked_today(n) else ""
                self.now_list.insert("end", f"{n}{mark}")

    def handle_register(self, disp, faces):
        for f in faces:
            draw_face(disp, f, GREEN if len(faces) == 1 else YELLOW)
        msg = f"{self.reg_name}: {len(self.reg_feats)}/{SAMPLES}"
        if len(faces) != 1:
            msg += "  - need exactly ONE face"
        cv2.putText(disp, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, YELLOW, 2)

        want = self.capture_requested or (
            self.auto_capture.get() and time.time() - self.last_capture > 1.0)
        if want and len(faces) == 1:
            self.reg_feats.append(self.engine.embed(self.last_frame, faces[0]))
            self.last_capture = time.time()
            self.progress["value"] = len(self.reg_feats)
            self.reg_info.config(text=f"{len(self.reg_feats)} / {SAMPLES}")
            disp[:] = cv2.addWeighted(disp, 0.5, np.full_like(disp, 255), 0.5, 0)  # flash
            if len(self.reg_feats) >= SAMPLES:
                self.finish_register()
        self.capture_requested = False

    # ---------- auto snapshot ----------
    def snap_due(self):
        if not self.auto_snap.get():
            return False
        try:
            cool = int(self.snap_cooldown.get())
        except (tk.TclError, ValueError):
            return False
        return time.time() - self.last_snap >= cool

    def save_auto_snap(self, disp):
        folder = os.path.join(BASE, "snapshots", "auto")
        os.makedirs(folder, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(os.path.join(folder, f"Unknown_{stamp}.jpg"), disp)  # with boxes drawn
        self.last_snap = time.time()
        self.status.set(f"📸 Unknown face saved  →  snapshots/auto/Unknown_{stamp}.jpg")

    def open_snaps(self):
        folder = os.path.join(BASE, "snapshots", "auto")
        os.makedirs(folder, exist_ok=True)
        if os.name == "nt":
            os.startfile(folder)
        else:
            messagebox.showinfo("Snapshots", folder)

    # ---------- register ----------
    def start_register(self):
        name = self.name_entry.get().strip()
        if not re.fullmatch(r"[A-Za-z0-9 _.-]{1,30}", name):
            messagebox.showwarning("Name", "Please type a name using English letters/numbers.")
            return
        if not self.cap:
            self.toggle_camera()
            if not self.cap:
                return
        if name in self.engine.db and not messagebox.askyesno(
                "Exists", f"'{name}' is already registered.\nAdd {SAMPLES} more samples?"):
            return
        self.mode, self.reg_name, self.reg_feats = "register", name, []
        self.last_capture = time.time()
        self.progress["value"] = 0
        self.reg_info.config(text=f"0 / {SAMPLES}")
        self.reg_start_btn.config(state="disabled")
        self.capture_btn.config(state="normal")
        self.cancel_btn.config(state="normal")
        self.focus_set()

    def request_capture(self):
        if self.mode == "register":
            self.capture_requested = True

    def finish_register(self):
        self.engine.db.setdefault(self.reg_name, []).extend(self.reg_feats)
        self.engine.save_db()
        name = self.reg_name
        self.end_register()
        self.refresh_people()
        messagebox.showinfo("Done", f"'{name}' registered "
                            f"({len(self.engine.db[name])} samples).")
        self.tabs.select(0)

    def cancel_register(self):
        self.end_register()

    def end_register(self):
        self.mode, self.reg_feats = "recognize", []
        self.seen_now = set()
        self.reg_start_btn.config(state="normal")
        self.capture_btn.config(state="disabled")
        self.cancel_btn.config(state="disabled")

    # ---------- people ----------
    def refresh_people(self):
        self.people.delete(*self.people.get_children())
        for name, feats in sorted(self.engine.db.items()):
            self.people.insert("", "end", iid=name, values=(name, len(feats)))

    def selected_person(self):
        sel = self.people.selection()
        if not sel:
            messagebox.showinfo("People", "Select a person first.")
            return None
        return sel[0]

    def delete_person(self):
        name = self.selected_person()
        if name and messagebox.askyesno("Delete", f"Delete '{name}' from the database?"):
            self.engine.db.pop(name, None)
            self.engine.save_db()
            self.refresh_people()

    def add_samples(self):
        name = self.selected_person()
        if name:
            self.name_entry.delete(0, "end")
            self.name_entry.insert(0, name)
            self.tabs.select(1)

    # ---------- attendance ----------
    def refresh_attendance(self):
        self.att_tree.delete(*self.att_tree.get_children())
        d = self.att.today()
        for r in reversed(self.att.rows):
            if self.show_all.get() or r["Date"] == d:
                self.att_tree.insert("", "end", values=(r["Name"], r["Date"], r["Time"]))

    def open_csv(self):
        if not os.path.exists(ATT_PATH):
            messagebox.showinfo("Attendance", "No attendance recorded yet.")
            return
        if os.name == "nt":
            os.startfile(ATT_PATH)
        else:
            messagebox.showinfo("Attendance", f"File: {ATT_PATH}")

    def clear_today(self):
        if messagebox.askyesno("Clear", "Remove all of today's attendance entries?"):
            self.att.clear_today()
            self.seen_now = set()
            self.refresh_attendance()

    # ---------- misc ----------
    def snapshot(self):
        if self.last_frame is None:
            return
        folder = os.path.join(BASE, "snapshots")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, datetime.datetime.now().strftime("snap_%Y%m%d_%H%M%S.jpg"))
        cv2.imwrite(path, self.last_frame)
        self.status.set(f"Snapshot saved: snapshots/{os.path.basename(path)}")

    def on_close(self):
        if self.cap:
            self.cap.release()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
