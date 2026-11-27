import cv2
import csv
import json
import time
import queue
import argparse
import threading
from pathlib import Path
from datetime import datetime
from collections import namedtuple

import serial
from ultralytics import YOLO

from database import insert_violation, insert_plate_recognition
from anpr.ocr import recognize_plate

BASE_DIR = Path(__file__).resolve().parent

FRAME_DIR = BASE_DIR / "evidence" / "frames"
VEHICLE_DIR = BASE_DIR / "evidence" / "vehicles"
PLATE_DIR = BASE_DIR / "evidence" / "plates"

for folder in [FRAME_DIR, VEHICLE_DIR, PLATE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

LIGHT_STATES = ("GREEN", "YELLOW", "RED")

VEHICLE_CLASSES = {
    1: "BICYCLE",
    2: "CAR",
    3: "MOTORCYCLE",
    5: "BUS",
    7: "TRUCK",
}

# Gói dữ liệu đi từ luồng video sang luồng YOLO.
# wall_ts: thời điểm (time.monotonic) mà frame này được "phát" theo FPS gốc.
FramePacket = namedtuple("FramePacket", ["frame_id", "video_ts", "wall_ts", "frame"])


# ============================================================
# SHARED OBJECTS
# ============================================================

class LightTimeline:
    """
    Lịch sử trạng thái đèn do ESP32 gửi, kèm timestamp (time.monotonic).
    Chỉ lưu khi trạng thái thay đổi. Tra cứu: trạng thái đèn tại thời điểm t.
    """

    def __init__(self, max_entries=1000):
        self._lock = threading.Lock()
        self._entries = []  # [(ts, state)]
        self._max = max_entries

    def update(self, state, ts):
        with self._lock:
            if self._entries and self._entries[-1][1] == state:
                return False
            self._entries.append((ts, state))
            if len(self._entries) > self._max:
                self._entries = self._entries[-self._max:]
            return True

    def get_at(self, t):
        with self._lock:
            for ts, state in reversed(self._entries):
                if ts <= t:
                    return state
        return "UNKNOWN"

    def latest(self):
        with self._lock:
            return self._entries[-1][1] if self._entries else "UNKNOWN"


class SharedFrame:
    """Giữ frame mới nhất để luồng chính hiển thị."""

    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None

    def set(self, frame):
        with self._lock:
            self._frame = frame

    def get(self):
        with self._lock:
            return self._frame


def put_latest(q, item):
    """Đưa item vào queue; nếu đầy thì bỏ frame cũ nhất (giữ frame mới)."""
    while True:
        try:
            q.put_nowait(item)
            return
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass


# ============================================================
# STOP LINE SELECTION (chạy ở luồng chính - bắt buộc với macOS)
# ============================================================

def select_stop_line(frame, json_path, video_path):
    points = []
    window_name = "Select Stop Line"

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((int(x), int(y)))

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, mouse_callback)

    selected_line = None

    while True:
        preview = frame.copy()

        for index, point in enumerate(points):
            cv2.circle(preview, point, 7, (0, 255, 255), -1)
            cv2.putText(
                preview, f"P{index + 1}",
                (point[0] + 10, point[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
            )

        if len(points) == 2:
            cv2.line(preview, points[0], points[1], (0, 255, 255), 3)

        instructions = [
            "Click 2 points to define the stop line",
            "R: reset | ENTER: confirm and save | Q: cancel"
        ]
        for i, instruction in enumerate(instructions):
            cv2.putText(
                preview, instruction, (20, 30 + i * 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )

        cv2.imshow(window_name, preview)
        key = cv2.waitKey(20) & 0xFF

        if key in (ord('r'), ord('R')):
            points.clear()
        elif key in (10, 13):
            if len(points) == 2:
                selected_line = points.copy()
                break
            print("Please click exactly two points before confirming.")
        elif key in (ord('q'), ord('Q'), 27):
            break

    cv2.destroyWindow(window_name)

    if selected_line is None:
        return None

    data = {
        "video": str(video_path),
        "line_start": list(selected_line[0]),
        "line_end": list(selected_line[1])
    }

    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    print(f"Stop line saved to: {json_path}")
    print(f"Start: {selected_line[0]} | End: {selected_line[1]}")

    return tuple(selected_line[0]), tuple(selected_line[1])


# ============================================================
# LINE CROSSING (giữ nguyên logic cũ)
# ============================================================

def signed_distance(point, line_start, line_end):
    px, py = point
    x1, y1 = line_start
    x2, y2 = line_end
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)


def check_line_crossing(previous_point, current_point, line_start, line_end, direction):
    d1 = signed_distance(previous_point, line_start, line_end)
    d2 = signed_distance(current_point, line_start, line_end)

    if direction == "positive_to_negative":
        crossed = d1 > 0 and d2 <= 0
    elif direction == "negative_to_positive":
        crossed = d1 < 0 and d2 >= 0
    else:
        crossed = (d1 > 0 and d2 <= 0) or (d1 < 0 and d2 >= 0)

    if not crossed:
        return False

    denominator = d1 - d2
    if abs(denominator) < 1e-9:
        return False

    t = d1 / denominator
    x = previous_point[0] + t * (current_point[0] - previous_point[0])
    y = previous_point[1] + t * (current_point[1] - previous_point[1])

    x1, y1 = line_start
    x2, y2 = line_end
    line_dx = x2 - x1
    line_dy = y2 - y1
    length_squared = line_dx ** 2 + line_dy ** 2

    if length_squared == 0:
        return False

    projection = ((x - x1) * line_dx + (y - y1) * line_dy) / length_squared
    return 0 <= projection <= 1


def save_events_csv(events, csv_path):
    if not events:
        return

    fieldnames = [
        "frame_id", "timestamp", "vehicle_id", "vehicle_type",
        "light_state", "violation", "x", "y", "violation_id"
    ]

    with open(csv_path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(events)


def save_violation_images(frame, box, track_id, frame_id):
    x1, y1, x2, y2 = map(int, box)
    height, width = frame.shape[:2]

    x1 = max(0, min(x1, width))
    x2 = max(0, min(x2, width))
    y1 = max(0, min(y1, height))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        return None, None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"violation_{timestamp}_ID{track_id}_F{frame_id}"

    frame_path = FRAME_DIR / f"{filename}.jpg"
    vehicle_path = VEHICLE_DIR / f"{filename}.jpg"

    frame_saved = cv2.imwrite(str(frame_path), frame)
    vehicle_saved = cv2.imwrite(str(vehicle_path), frame[y1:y2, x1:x2])

    if not frame_saved or not vehicle_saved:
        print("[ERROR] Cannot save evidence images!")
        return None, None

    print(f"[IMAGE] Frame saved: {frame_path}")
    print(f"[IMAGE] Vehicle saved: {vehicle_path}")

    return (
        str(frame_path.relative_to(BASE_DIR)),
        str(vehicle_path.relative_to(BASE_DIR)),
    )


# ============================================================
# THREAD 1 - ESP32
# ============================================================

def esp32_thread(esp32, timeline, stop_event):
    """Đọc Serial liên tục, ghi trạng thái đèn + timestamp. Không chờ ai."""
    while not stop_event.is_set():
        try:
            raw = esp32.readline()  # timeout 0.1s nên vòng lặp vẫn kiểm tra được stop_event
        except (serial.SerialException, OSError) as e:
            print(f"[ESP32] Serial error: {e}")
            break

        if not raw:
            continue

        message = raw.decode("utf-8", errors="ignore").strip()

        if message in LIGHT_STATES:
            if timeline.update(message, time.monotonic()):
                print("Trang thai den:", message)


# ============================================================
# THREAD 2 - VIDEO
# ============================================================

def video_thread(cap, fps, frame_queue, display, t0, stop_event):
    """
    Đọc video và phát theo FPS gốc (không chờ YOLO).
    wall_ts của frame n = t0 + (n-1)/fps, cùng đồng hồ monotonic với ESP32.
    """
    frame_id = 0

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        video_ts = (frame_id - 1) / fps
        wall_ts = t0 + video_ts

        # Phát đúng nhịp FPS gốc
        delay = wall_ts - time.monotonic()
        if delay > 0:
            time.sleep(delay)

        display.set(frame)
        put_latest(frame_queue, FramePacket(frame_id, video_ts, wall_ts, frame))

    put_latest(frame_queue, None)  # báo hiệu hết video
    print("[VIDEO] Finished reading video.")


# ============================================================
# THREAD 3 - YOLO + TRACKING + EVIDENCE
# ============================================================

def yolo_thread(
    args, model, frame_queue, timeline, writer,
    line_start, line_end, annotated_display,
    events, csv_path, stop_event, fps
):
    track_history = {}
    processed_tracks = set()
    event_by_track = {}

    while not stop_event.is_set():
        try:
            packet = frame_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        if packet is None:
            break

        frame = packet.frame
        frame_id = packet.frame_id

        # Trạng thái đèn TẠI THỜI ĐIỂM của frame này (không phải "bây giờ")
        light_state = timeline.get_at(packet.wall_ts + args.light_offset)

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[1, 2, 3, 5, 7],
            conf=args.conf,
            imgsz=640,
            verbose=False
        )

        annotated = results[0].plot()
        cv2.line(annotated, line_start, line_end, (255, 255, 0), 3)

        for result in results:
            if result.boxes is None:
                continue

            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            confidences = result.boxes.conf.cpu().numpy()

            # In danh sách phát hiện mỗi 30 frame
            if frame_id % 30 == 0:
                print(f"\n--- Frame {frame_id} ---")
                for class_id, confidence in zip(classes, confidences):
                    print(
                        f"{model.names[class_id]} "
                        f"(ID={class_id}) - Confidence: {confidence:.3f}"
                    )

            if result.boxes.id is None:
                continue

            ids = result.boxes.id.cpu().numpy().astype(int)

            for box, track_id, class_id, confidence in zip(boxes, ids, classes, confidences):
                if class_id not in VEHICLE_CLASSES:
                    continue

                x1, y1, x2, y2 = map(int, box)
                center_x = (x1 + x2) // 2
                bottom_y = y2
                current_point = (center_x, bottom_y)

                previous_point = track_history.get(track_id)

                if previous_point is not None and track_id not in processed_tracks:
                    crossed = check_line_crossing(
                        previous_point, current_point,
                        line_start, line_end, args.direction
                    )

                    if crossed:
                        violation = (light_state == "RED")
                        event_time = datetime.now()

                        event = {
                            "frame_id": frame_id,
                            "timestamp": round(packet.video_ts, 3),
                            "vehicle_id": int(track_id),
                            "vehicle_type": VEHICLE_CLASSES[class_id],
                            "light_state": light_state,
                            "violation": violation,
                            "x": center_x,
                            "y": bottom_y
                        }

                        if violation:
                            frame_path, vehicle_path = save_violation_images(
                                frame, box, track_id, frame_id
                            )

                            if frame_path and vehicle_path:
                                violation_id = insert_violation(
                                    camera_id=1,
                                    vehicle_type=VEHICLE_CLASSES[class_id].lower(),
                                    tracker_vehicle_id=int(track_id),
                                    violation_time=event_time,
                                    confidence=float(confidence),
                                    evidence_path=frame_path,
                                    vehicle_image_path=vehicle_path,
                                    frame_id=int(frame_id)
                                )

                                if violation_id:
                                    event["violation_id"] = violation_id

                                    print(f"[ANPR] Processing vehicle ID {track_id}...")
                                    ocr_result = recognize_plate(vehicle_path)

                                    insert_plate_recognition(
                                        violation_id=violation_id,
                                        predicted_plate=ocr_result["predicted_plate"],
                                        ocr_confidence=ocr_result["ocr_confidence"],
                                        plate_image_path=None
                                    )

                                    print(
                                        f"[ANPR] Result: "
                                        f"{ocr_result['predicted_plate']} | "
                                        f"Confidence: {ocr_result['ocr_confidence']}"
                                    )
                            else:
                                print("[ERROR] Cannot save violation images!")

                        events.append(event)
                        event_by_track[track_id] = event
                        save_events_csv(events, csv_path)
                        processed_tracks.add(track_id)

                        print(
                            f"[EVENT] Frame {frame_id} | Vehicle {track_id} | "
                            f"Light: {light_state} | Violation: {violation}"
                        )

                        if violation:
                            print(
                                f"\n!!! VI PHAM VUOT DEN DO !!!\n"
                                f"    Frame: {frame_id} | Time: {packet.video_ts:.2f}s\n"
                                f"    {VEHICLE_CLASSES[class_id]} "
                                f"(ID={class_id}) - Track ID: {track_id} - "
                                f"Confidence: {confidence:.3f}\n"
                                f"    Vi tri: ({center_x}, {bottom_y}) | "
                                f"Den: {light_state}\n"
                            )

                track_history[track_id] = current_point

                # Vẽ kết quả
                color = (0, 255, 0)
                label = f"{VEHICLE_CLASSES[class_id]} ID:{track_id}"

                ev = event_by_track.get(track_id)
                if ev and ev["violation"]:
                    color = (0, 0, 255)
                    label += " VIOLATION"

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.circle(annotated, current_point, 5, (255, 0, 0), -1)
                cv2.putText(
                    annotated, label, (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                )

        cv2.putText(
            annotated, f"Light: {light_state}", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0,
            (0, 0, 255) if light_state == "RED" else (0, 255, 0), 2
        )

        writer.write(annotated)
        annotated_display.set(annotated)

    print("[YOLO] Finished processing.")


# ============================================================
# MAIN
# ============================================================

def main(args):
    model = YOLO(args.model)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video resolution: {width}x{height} | FPS: {fps}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    csv_path = output_path.with_name(output_path.stem + "_events.csv")
    top_line_path = output_path.parent / "top_line.json"

    # Chọn vạch dừng trên frame đầu (luồng chính)
    ret, first_frame = cap.read()
    if not ret:
        cap.release()
        writer.release()
        raise RuntimeError("Cannot read the first frame from video.")

    selected_line = select_stop_line(first_frame, top_line_path, args.video)
    if selected_line is None:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
        print("Stop line selection cancelled. Detection was not started.")
        return

    line_start, line_end = selected_line

    # Phát lại video từ frame đầu tiên
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Mở Serial ESP32
    esp32 = serial.Serial(args.serial_port, args.baud, timeout=0.1)
    time.sleep(2)  # chờ ESP32 khởi động
    esp32.reset_input_buffer()

    timeline = LightTimeline()
    frame_queue = queue.Queue(maxsize=args.queue_size)
    raw_display = SharedFrame()
    annotated_display = SharedFrame()
    events = []
    stop_event = threading.Event()

    t_esp = threading.Thread(
        target=esp32_thread, args=(esp32, timeline, stop_event),
        name="esp32", daemon=True
    )

    # Cho ESP32 thread chạy trước một chút để có trạng thái đèn ban đầu
    t_esp.start()
    time.sleep(0.5)

    t0 = time.monotonic()

    t_video = threading.Thread(
        target=video_thread,
        args=(cap, fps, frame_queue, raw_display, t0, stop_event),
        name="video", daemon=True
    )
    t_yolo = threading.Thread(
        target=yolo_thread,
        args=(args, model, frame_queue, timeline, writer,
              line_start, line_end, annotated_display,
              events, csv_path, stop_event, fps),
        name="yolo", daemon=True
    )

    t_video.start()
    t_yolo.start()

    print("Started: ESP32 thread, video thread, YOLO thread. Press Q to quit.")

    # Luồng chính: chỉ hiển thị (imshow phải ở main thread trên macOS)
    try:
        while t_yolo.is_alive() and not stop_event.is_set():
            raw = raw_display.get()
            if raw is not None:
                preview = raw.copy()
                cv2.line(preview, line_start, line_end, (0, 255, 255), 3)
                cv2.putText(
                    preview, f"Light (live): {timeline.latest()}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2
                )
                cv2.imshow("Original Video - Processing", preview)

            if args.show:
                annotated = annotated_display.get()
                if annotated is not None:
                    cv2.imshow("Red Light Detection", annotated)

            if cv2.waitKey(10) & 0xFF == ord("q"):
                break
    finally:
        stop_event.set()
        t_video.join(timeout=3)
        t_yolo.join(timeout=10)
        t_esp.join(timeout=2)

        cap.release()
        writer.release()
        esp32.close()
        cv2.destroyAllWindows()

    save_events_csv(events, csv_path)

    print("\nDetection completed!")
    print(f"Output video: {output_path}")
    print(f"Event CSV: {csv_path}")
    print(f"Total crossing events: {len(events)}")
    print("Red-light violations:", sum(e["violation"] for e in events))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--video", default="hn_KimMa.mp4")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--output", default="output/red_light_result.mp4")
    parser.add_argument(
        "--direction",
        choices=["positive_to_negative", "negative_to_positive", "both"],
        default="positive_to_negative"
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--show", action="store_true")

    parser.add_argument("--serial-port", default="/dev/cu.usbserial-0001")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument(
        "--queue-size", type=int, default=2,
        help="Số frame tối đa chờ YOLO; đầy thì bỏ frame cũ, giữ frame mới."
    )
    parser.add_argument(
        "--light-offset", type=float, default=0.0,
        help="Bù độ trễ (giây) khi tra trạng thái đèn theo thời gian frame. "
             "Dương = tra trạng thái đèn muộn hơn."
    )

    main(parser.parse_args())