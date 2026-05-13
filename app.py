import atexit
import base64
import io
import json
import logging
import os
import pickle
import threading
import time
from datetime import date, datetime

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request
from flask_cors import CORS
from PIL import Image

try:
    import face_recognition

    FR = True
except ImportError:
    FR = False

app = Flask(__name__)
CORS(app)
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DATA_DIR = "face_data"
ATTENDANCE_FILE = os.path.join(DATA_DIR, "attendance.json")
ENCODINGS_FILE = os.path.join(DATA_DIR, "encodings.pkl")
os.makedirs(DATA_DIR, exist_ok=True)

known_encodings = []
known_names = []
attendance_log = {}
cam_lock = threading.Lock()
face_lock = threading.Lock()
_camera = None


def json_error(message, status_code):
    return jsonify({"success": False, "error": message}), status_code


@app.errorhandler(404)
def not_found(_error):
    return json_error("API route not found. Check the URL used by your frontend.", 404)


@app.errorhandler(405)
def method_not_allowed(_error):
    return json_error("Method not allowed for this route.", 405)


@app.errorhandler(500)
def internal_error(error):
    log.error("Unhandled server error: %s", error, exc_info=True)
    return json_error("Internal server error", 500)


def get_camera():
    global _camera
    if _camera is None or not _camera.isOpened():
        _camera = cv2.VideoCapture(0)
        _camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        _camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        time.sleep(0.5)
    return _camera


def read_frame():
    with cam_lock:
        cam = get_camera()
        ok, frame = cam.read()
        return ok, frame


def release_camera():
    global _camera
    with cam_lock:
        if _camera is not None and _camera.isOpened():
            _camera.release()
        _camera = None


atexit.register(release_camera)


def load_encodings():
    global known_encodings, known_names
    if os.path.exists(ENCODINGS_FILE):
        try:
            with open(ENCODINGS_FILE, "rb") as f:
                data = pickle.load(f)
                with face_lock:
                    known_encodings = data.get("encodings", [])
                    known_names = data.get("names", [])
        except Exception as e:
            log.error("Load error: %s", e)


def save_encodings():
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump({"encodings": known_encodings, "names": known_names}, f)


def load_attendance():
    global attendance_log
    if os.path.exists(ATTENDANCE_FILE):
        try:
            with open(ATTENDANCE_FILE, encoding="utf-8") as f:
                attendance_log = json.load(f)
        except Exception as e:
            log.error("Attendance load error: %s", e)


def save_attendance():
    with open(ATTENDANCE_FILE, "w", encoding="utf-8") as f:
        json.dump(attendance_log, f, indent=2)


def mark_attendance(name):
    today = str(date.today())
    attendance_log.setdefault(name, [])
    if any(entry.startswith(today) for entry in attendance_log[name]):
        return False
    attendance_log[name].append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    save_attendance()
    return True


def decode_image(image_data):
    if not image_data:
        return None

    if "," in image_data:
        image_data = image_data.split(",", 1)[1]

    try:
        image_bytes = base64.b64decode(image_data)
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return np.array(pil_image, dtype=np.uint8)
    except Exception as e:
        log.error("Image decode error: %s", e)
        return None


def camera_frame_to_rgb(frame):
    if frame is None:
        return None

    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)

    if len(frame.shape) == 2:
        rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    elif len(frame.shape) == 3 and frame.shape[2] == 4:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
    elif len(frame.shape) == 3 and frame.shape[2] == 3:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    else:
        return None

    return np.ascontiguousarray(rgb, dtype=np.uint8)


def ensure_face_recognition_image(image):
    if image is None:
        return None

    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    if len(image.shape) == 2:
        image = np.stack((image,) * 3, axis=-1)
    elif len(image.shape) == 3 and image.shape[2] == 3:
        pass
    elif len(image.shape) == 3 and image.shape[2] == 4:
        image = Image.fromarray(image).convert("RGB")
        image = np.array(image, dtype=np.uint8)
    else:
        return None

    image = Image.fromarray(image).convert("RGB")
    image = np.asarray(image, dtype=np.uint8)
    return np.ascontiguousarray(image)


def process_frame(frame):
    info = []
    if frame is None:
        return frame, info

    small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    with face_lock:
        enc_snapshot = list(known_encodings)
        name_snapshot = list(known_names)

    if FR and enc_snapshot:
        try:
            locs = face_recognition.face_locations(rgb, model="hog")
            encs = face_recognition.face_encodings(rgb, locs)

            for enc, loc in zip(encs, locs):
                top, right, bottom, left = [v * 2 for v in loc]
                dists = face_recognition.face_distance(enc_snapshot, enc)
                idx = int(np.argmin(dists))
                conf = 1 - float(dists[idx])
                name = name_snapshot[idx] if conf > 0.45 else "Unknown"
                color = (0, 210, 80) if name != "Unknown" else (0, 60, 240)

                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.rectangle(frame, (left, bottom - 26), (right, bottom), color, cv2.FILLED)
                cv2.putText(
                    frame,
                    f"{name} {conf:.0%}",
                    (left + 5, bottom - 8),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.52,
                    (255, 255, 255),
                    1,
                )

                new_att = mark_attendance(name) if name != "Unknown" else False
                info.append(
                    {
                        "name": name,
                        "confidence": round(conf, 3),
                        "is_live": True,
                        "liveness_status": "OK",
                        "new_attendance": new_att,
                    }
                )
        except Exception as e:
            log.error("Recognition error: %s", e, exc_info=True)
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cas = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        for (x, y, w, h) in cas.detectMultiScale(gray, 1.1, 5):
            cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 180, 255), 2)
            cv2.putText(frame, "Face", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 180, 255), 1)
            info.append(
                {
                    "name": "Unknown",
                    "confidence": 0,
                    "is_live": True,
                    "liveness_status": "N/A",
                    "new_attendance": False,
                }
            )

    cv2.putText(
        frame,
        datetime.now().strftime("%H:%M:%S"),
        (10, frame.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (180, 180, 180),
        1,
    )
    return frame, info


def gen_frames():
    while True:
        ok, frame = read_frame()
        if not ok:
            time.sleep(0.05)
            continue

        annotated, _ = process_frame(frame)
        if annotated is None:
            continue

        ret, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ret:
            continue

        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"


@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/capture_frame")
def capture_frame():
    try:
        ok, frame = read_frame()
        if not ok:
            return json_error("Camera read failed", 500)

        annotated, faces = process_frame(frame)
        if annotated is None:
            return json_error("Frame processing failed", 500)

        ret, buf = cv2.imencode(".jpg", annotated)
        if not ret:
            return json_error("Could not encode frame", 500)

        return jsonify({"success": True, "image": base64.b64encode(buf).decode(), "faces": faces})
    except Exception as e:
        log.error("Capture error: %s", e, exc_info=True)
        return json_error(str(e), 500)


@app.route("/api/register_face", methods=["POST"])
@app.route("/api/register", methods=["POST"])
@app.route("/register_face", methods=["POST"])
def register_face():
    try:
        if not FR:
            return json_error("face_recognition is not installed", 501)

        data = request.get_json(silent=True) or {}
        name = (data.get("name") or request.form.get("name") or "").strip()
        image_data = data.get("image") or request.form.get("image") or ""
        rgb = decode_image(image_data)

        if not name:
            return json_error("Name is required", 400)

        if rgb is None:
            ok, frame = read_frame()
            if not ok or frame is None:
                return json_error("Could not capture from camera", 500)
            rgb = camera_frame_to_rgb(frame)

        rgb = ensure_face_recognition_image(rgb)
        if rgb is None:
            return json_error("Unsupported image format. Please use a normal JPG or PNG image.", 400)

        try:
            locs = face_recognition.face_locations(rgb, model="hog")
            encs = face_recognition.face_encodings(rgb, locs)
        except RuntimeError as e:
            if "Unsupported image type" in str(e):
                return json_error(
                    "face_recognition rejected the image even after RGB conversion. "
                    "This is usually caused by incompatible numpy/dlib versions. "
                    "Run: pip install \"numpy<2\" --force-reinstall",
                    500,
                )
            raise

        if not encs:
            return json_error("No face detected. Look at the camera in good light.", 400)

        enc = encs[0]
        with face_lock:
            if name in known_names:
                known_encodings[known_names.index(name)] = enc
                msg = f"Updated face for {name}"
            else:
                known_encodings.append(enc)
                known_names.append(name)
                msg = f"Registered {name} successfully!"
            save_encodings()
            total = len(known_names)

        return jsonify({"success": True, "message": msg, "total_faces": total})
    except Exception as e:
        log.error("Register error: %s", e, exc_info=True)
        return json_error(str(e), 500)


@app.route("/api/delete_face", methods=["POST"])
def delete_face():
    try:
        data = request.get_json(silent=True) or {}
        name = (data.get("name") or "").strip()
        if not name:
            return json_error("Name is required", 400)

        with face_lock:
            if name in known_names:
                i = known_names.index(name)
                known_names.pop(i)
                known_encodings.pop(i)
                save_encodings()
                return jsonify({"success": True, "message": f"Deleted {name}"})

        return json_error(f"{name} not found", 404)
    except Exception as e:
        log.error("Delete error: %s", e, exc_info=True)
        return json_error(str(e), 500)


@app.route("/api/faces")
def list_faces():
    with face_lock:
        return jsonify({"success": True, "faces": list(known_names), "count": len(known_names)})


@app.route("/api/attendance")
def get_attendance():
    date_filter = request.args.get("date", "")
    result = {}
    for name, timestamps in attendance_log.items():
        filtered = [t for t in timestamps if t.startswith(date_filter)] if date_filter else timestamps
        if filtered:
            result[name] = filtered
    return jsonify({"success": True, "attendance": result, "date_filter": date_filter})


@app.route("/api/attendance/today")
def today_attendance():
    today = str(date.today())
    present = []
    for name, timestamps in attendance_log.items():
        for timestamp in timestamps:
            if timestamp.startswith(today):
                present.append({"name": name, "time": timestamp})
                break
    return jsonify({"success": True, "date": today, "present": present, "count": len(present)})


@app.route("/api/attendance/clear", methods=["POST"])
def clear_attendance():
    global attendance_log
    attendance_log = {}
    save_attendance()
    return jsonify({"success": True, "message": "Cleared"})


@app.route("/api/status")
def status():
    with cam_lock:
        cam_ok = get_camera().isOpened()
    with face_lock:
        names = list(known_names)
    return jsonify(
        {
            "success": True,
            "camera": cam_ok,
            "face_recognition_available": FR,
            "registered_faces": len(names),
            "attendance_records": sum(len(v) for v in attendance_log.values()),
            "names": names,
        }
    )


@app.route("/")
def index():
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
    try:
        with open(html_path, encoding="utf-8") as f:
            return f.read()
    except Exception:
        return (
            "<h1>FaceID Running!</h1>"
            "<p>index.html not found. API is working at /api/status</p>"
        )


if __name__ == "__main__":
    load_encodings()
    load_attendance()
    print("\n" + "=" * 52)
    print("  FaceID System  ->  http://localhost:5050")
    print("=" * 52 + "\n")
    try:
        app.run(host="0.0.0.0", port=5050, debug=True, threaded=True)
    finally:
        release_camera()
