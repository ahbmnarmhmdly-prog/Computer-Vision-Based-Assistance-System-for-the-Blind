import cv2
import numpy as np
import pyttsx3
import threading
import tkinter as tk
from tkinter import scrolledtext
from PIL import Image, ImageTk
import speech_recognition as sr
import time

# ---------- Load classes ----------
with open("coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

# ---------- Danger levels ----------
danger_levels = {
    "car": 5,
    "bus": 5,
    "truck": 5,
    "motorbike": 4,
    "bicycle": 3,
    "person": 3,
    "dog": 2,
    "chair": 1,
    "tv": 1
}

# ---------- Load YOLO ----------
net = cv2.dnn.readNet("yolov4-tiny.weights", "yolov4-tiny.cfg")
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

# ---------- Distance estimation ----------
def estimate_distance(w, h, fw, fh):
    ratio = (w * h) / (fw * fh)
    if ratio > 0.20:
        return "very close"
    elif ratio > 0.10:
        return "close"
    elif ratio > 0.04:
        return "medium"
    elif ratio > 0.015:
        return "far"
    else:
        return "very far"

def estimate_direction(cx, fw):
    if cx < fw / 3:
        return "on the left"
    elif cx > 2 * fw / 3:
        return "on the right"
    else:
        return "in front"

# ---------- Tracking helper ----------
def center_distance(c1, c2):
    return ((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2) ** 0.5

# ---------- Speech ----------
def speak_async(text):
    def run():
        engine = pyttsx3.init()
        engine.setProperty("rate", 150)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    threading.Thread(target=run, daemon=True).start()

# ---------- Main Application ----------
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Blind Assistance System")
        self.root.geometry("960x600")

        self.cap = None
        self.running = False
        self.last_spoken_object = ""

        # cooldown
        self.last_speak_time = 0
        self.speak_cooldown = 2.0

        self.listening = False

        self.photo_original = None
        self.photo_processed = None

        self.last_draw_objects = []
        self.miss_frames = 0
        self.max_miss = 4

        # tracking memory
        self.prev_centers = {}
        self.track_distance_thresh = 60

        # approaching memory
        self.prev_ratios = {}
        self.approach_gain = 1.5
        self.approach_threshold = 1.15

        # log filter
        self.last_logged_text = ""

        self.create_camera_interface()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    # ---------- واجهة المستخدم ----------
    def create_camera_interface(self):
        main_frame = tk.Frame(self.root, bg="#f5f5f5")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        title = tk.Label(main_frame, text="نظام مساعدة المكفوفين بالرؤية",
                         font=("Segoe UI", 20, "bold"),
                         bg="#f5f5f5", fg="#333333")
        title.pack(pady=(0, 10))

        content_frame = tk.Frame(main_frame, bg="#f5f5f5")
        content_frame.pack(fill=tk.BOTH, expand=True)

        left = tk.LabelFrame(content_frame, text="كاميرا",
                             font=("Segoe UI", 14, "bold"),
                             fg="#555555", bg="white", bd=2, relief=tk.RIDGE)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0,10), pady=5)

        right = tk.LabelFrame(content_frame, text="التحكم وسجل الأحداث",
                              font=("Segoe UI", 14, "bold"),
                              fg="#555555", bg="white", bd=2, relief=tk.RIDGE)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10,0), pady=5)

        self.canvas_original = tk.Canvas(left, bg="black", width=320, height=240)
        self.canvas_original.pack(padx=5, pady=5, side=tk.LEFT)

        self.canvas_processed = tk.Canvas(left, bg="black", width=320, height=240)
        self.canvas_processed.pack(padx=5, pady=5, side=tk.RIGHT)

        self.btn_start = tk.Button(right, text="▶ تشغيل الكاميرا",
                                   width=20, height=2,
                                   bg="#4CAF50", fg="white",
                                   font=("Segoe UI", 12, "bold"),
                                   command=self.start_camera)
        self.btn_start.pack(pady=(15, 10), padx=10)

        self.btn_stop = tk.Button(right, text="⏹ إيقاف الكاميرا",
                                  width=20, height=2,
                                  bg="#f44336", fg="white",
                                  font=("Segoe UI", 12, "bold"),
                                  state="disabled",
                                  command=self.stop_camera)
        self.btn_stop.pack(pady=(0, 15), padx=10)

        self.log = scrolledtext.ScrolledText(right, width=40, height=18,
                                             state="disabled",
                                             font=("Segoe UI", 11),
                                             bg="#f9f9f9", fg="#222222",
                                             bd=2, relief=tk.SUNKEN)
        self.log.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

    # ---------- تشغيل الكاميرا ----------
    def start_camera(self):
        if self.running:
            return
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.running = True
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.update_frame()
        speak_async("تم تشغيل الكاميرا")

    # ---------- إيقاف الكاميرا ----------
    def stop_camera(self):
        if not self.running:
            return
        self.running = False
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        if self.cap:
            self.cap.release()
        self.canvas_original.delete("all")
        self.canvas_processed.delete("all")
        self.last_spoken_object = ""
        self.last_draw_objects = []
        self.miss_frames = 0
        self.prev_centers = {}
        self.prev_ratios = {}
        self.clear_log()
        speak_async("تم إيقاف الكاميرا")

    def clear_log(self):
        self.log.config(state="normal")
        self.log.delete('1.0', tk.END)
        self.log.config(state="disabled")

    # ---------- معالجة كل إطار ----------
    def update_frame(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.stop_camera()
            return

        frame = cv2.resize(frame, (640, 480))
        H, W = frame.shape[:2]

        # نسخة أصلية للعرض
        frame_original = cv2.resize(frame.copy(), (320, 240))
        frame_original_rgb = cv2.cvtColor(frame_original, cv2.COLOR_BGR2RGB)
        self.photo_original = ImageTk.PhotoImage(Image.fromarray(frame_original_rgb))
        self.canvas_original.create_image(0, 0, anchor=tk.NW, image=self.photo_original)

        # الكشف باستخدام YOLO
        blob = cv2.dnn.blobFromImage(frame, 1/255, (416,416), swapRB=True)
        net.setInput(blob)
        outs = net.forward(output_layers)

        boxes, confidences, ids = [], [], []

        for out in outs:
            for det in out:
                scores = det[5:]
                cid = np.argmax(scores)
                conf = scores[cid]
                if conf > 0.5:
                    cx, cy, w, h = int(det[0]*W), int(det[1]*H), int(det[2]*W), int(det[3]*H)
                    x, y = int(cx - w/2), int(cy - h/2)
                    boxes.append([x,y,w,h])
                    confidences.append(float(conf))
                    ids.append(cid)

        idxs = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

        detected_objects = []
        if len(idxs) > 0:
            for i in idxs.flatten():
                x, y, w, h = boxes[i]
                label = classes[ids[i]]
                ratio = (w*h)/(W*H)
                danger = danger_levels.get(label, 1)

                prev = self.prev_ratios.get(label, ratio)
                growth = ratio / prev if prev > 0 else 1.0
                approaching = growth > self.approach_threshold
                bonus = self.approach_gain if approaching else 1.0

                score = danger * ratio * bonus

                cx_center = x + w//2
                cy_center = y + h//2
                center = (cx_center, cy_center)

                tracked = False
                if label in self.prev_centers:
                    if center_distance(self.prev_centers[label], center) < self.track_distance_thresh:
                        tracked = True

                detected_objects.append({
                    "label": label,
                    "ratio": ratio,
                    "score": score,
                    "distance": estimate_distance(w,h,W,H),
                    "direction": estimate_direction(cx_center,W),
                    "box": (x,y,w,h),
                    "center": center,
                    "tracked": tracked,
                    "approaching": approaching
                })

        # حفظ المراكز والنسب للإطار التالي
        self.prev_centers = {obj["label"]: obj["center"] for obj in detected_objects}
        self.prev_ratios = {obj["label"]: obj["ratio"] for obj in detected_objects}

        # ---------- إخراج صوتي ----------
        if detected_objects:
            detected_objects.sort(key=lambda obj: obj["score"], reverse=True)
            most = detected_objects[0]
            if most["approaching"]:
                text_to_speak = f"{most['label']} approaching {most['direction']}"
            else:
                text_to_speak = f"{most['label']} {most['distance']} {most['direction']}"
            now = time.time()
            if (text_to_speak != self.last_spoken_object) and (now - self.last_speak_time > self.speak_cooldown):
                speak_async(text_to_speak)
                self.last_spoken_object = text_to_speak
                self.last_speak_time = now
        else:
            self.last_spoken_object = ""

        if detected_objects:
            self.last_draw_objects = detected_objects
            self.miss_frames = 0
        else:
            self.miss_frames += 1

        draw_objects = detected_objects if detected_objects else (
            self.last_draw_objects if self.miss_frames <= self.max_miss else []
        )

        # ---------- رسم المستطيلات مع تثبيت الحركة ----------
        for obj in draw_objects:
            x, y, w, h = obj["box"]

            # ----------- تثبيت الحركة (Smoothing) ----------
            if "smooth_box" in obj:
                old_x, old_y, old_w, old_h = obj["smooth_box"]
                x = int(old_x*0.7 + x*0.3)
                y = int(old_y*0.7 + y*0.3)
                w = int(old_w*0.7 + w*0.3)
                h = int(old_h*0.7 + h*0.3)
            obj["smooth_box"] = (x, y, w, h)
            # ---------------------------------------------

            # تحديد اللون حسب المسافة
            dist = obj["distance"]
            if dist == "very close":
                color=(0,0,255)
            elif dist in ["close","medium"]:
                color=(0,255,255)
            else:
                color=(0,255,0)

            txt=f"{obj['label']} | {obj['distance']} | {obj['direction']}"
            cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)
            cv2.putText(frame,txt,(x,y-8),cv2.FONT_HERSHEY_SIMPLEX,0.5,color,2)

            if txt != self.last_logged_text:
                self.add_log(txt)
                self.last_logged_text = txt

        # ---------- تحسين الصورة بعد الرسم ----------
        frame_processed = cv2.resize(frame, (320, 240))
        lab = cv2.cvtColor(frame_processed, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        lab = cv2.merge((l, a, b))
        frame_processed = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        kernel = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])
        frame_processed = cv2.filter2D(frame_processed, -1, kernel)
        frame_processed_rgb = cv2.cvtColor(frame_processed, cv2.COLOR_BGR2RGB)
        self.photo_processed = ImageTk.PhotoImage(Image.fromarray(frame_processed_rgb))
        self.canvas_processed.create_image(0,0,anchor=tk.NW,image=self.photo_processed)

        self.root.after(30,self.update_frame)

    # ---------- إضافة السجل ----------
    def add_log(self,text):
        self.log.config(state="normal")
        self.log.insert(tk.END,text+"\n")
        self.log.see(tk.END)
        self.log.config(state="disabled")

    # ---------- التعرف على الأوامر الصوتية ----------
    def start_listening(self):
        if self.listening: return
        self.listening=True
        threading.Thread(target=self.listen_commands,daemon=True).start()

    def listen_commands(self):
        recognizer=sr.Recognizer()
        mic=sr.Microphone()
        with mic as source:
            recognizer.adjust_for_ambient_noise(source)

        while self.listening:
            with mic as source:
                try:
                    audio=recognizer.listen(source,phrase_time_limit=3)
                except:
                    continue
            try:
                command=recognizer.recognize_google(audio,language="ar-EG").lower()
                if "افتح الكاميرا" in command or "شغل الكاميرا" in command:
                    self.root.after(0,self.start_camera)
                elif "اقفل الكاميرا" in command or "أوقف الكاميرا" in command:
                    self.root.after(0,self.stop_camera)
            except:
                pass

    def stop_listening(self):
        self.listening=False

    # ---------- إغلاق التطبيق ----------
    def close(self):
        self.stop_listening()
        self.stop_camera()
        self.root.destroy()

# ---------- Run ----------
if __name__=="__main__":
    root=tk.Tk()
    app=App(root)
    app.start_listening()
    root.mainloop()
