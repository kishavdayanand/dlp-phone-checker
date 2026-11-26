import ctypes
import threading
import time
import tkinter as tk
import cv2
import numpy as np
from PIL import Image, ImageGrab, ImageTk
from ultralytics import YOLOWorld

# ==========================================
# Configuration
# ==========================================
TARGET_CLASSES = ["cell phone", "smartphone", "camera"]
CONFIDENCE_THRESHOLD = 0.45      # Lower to 0.35 in dim lighting; raise to 0.60 to reduce false alarms
COOLDOWN_SECONDS = 2.5           # Keep screen blurred for 2.5s after a phone/camera leaves view
BLUR_KERNEL = (99, 99)           # Must be odd numbers; larger = heavier blur
SHOW_WEBCAM_PREVIEW = True       # Set to False for silent background operation
CAMERA_INDEX = 0                 # 0 is default built-in/USB webcam

# Camera obstruction (covered lens) thresholds
COVERED_DARK_THRESHOLD = 18.0    # Mean brightness (0-255); triggers if lens is covered in darkness
COVERED_FLAT_THRESHOLD = 8.0     # Pixel contrast (std dev); triggers if covered by finger/paper
COVERED_CONSECUTIVE_FRAMES = 5   # Frames required before triggering (~0.3s debounce)

# ==========================================
# Windows DPI & Multi-Monitor Metrics
# ==========================================
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

user32 = ctypes.windll.user32
VIRTUAL_X = user32.GetSystemMetrics(76)      # SM_XVIRTUALSCREEN
VIRTUAL_Y = user32.GetSystemMetrics(77)      # SM_YVIRTUALSCREEN
VIRTUAL_W = user32.GetSystemMetrics(78)      # SM_CXVIRTUALSCREEN
VIRTUAL_H = user32.GetSystemMetrics(79)      # SM_CYVIRTUALSCREEN
PRIMARY_W = user32.GetSystemMetrics(0)       # SM_CXSCREEN
PRIMARY_H = user32.GetSystemMetrics(1)       # SM_CYSCREEN


class CleanRoomGuard:
    def __init__(self):
        self.running = True
        self.last_detected_time = 0.0
        self.camera_covered = False
        self.covered_streak = 0
        self.active_alert_mode = None  # None, "device", or "covered"
        self.photo_ref = None

        print("[*] Loading detection model...")
        self.model = YOLOWorld("yolov8s-worldv2.pt")
        self.model.set_classes(TARGET_CLASSES)

        # Initialize hidden fullscreen overlay on the main thread
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.geometry(f"{VIRTUAL_W}x{VIRTUAL_H}+{VIRTUAL_X}+{VIRTUAL_Y}")

        self.canvas = tk.Canvas(
            self.root,
            width=VIRTUAL_W,
            height=VIRTUAL_H,
            highlightthickness=0,
            bg="#111111",
        )
        self.canvas.pack(fill="both", expand=True)
        self.root.withdraw()

    def _capture_blurred_desktop(self) -> ImageTk.PhotoImage:
        """Captures all monitors, applies heavy Gaussian blur, and darkens slightly."""
        screenshot = ImageGrab.grab(all_screens=True)
        bgr = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        blurred = cv2.GaussianBlur(bgr, BLUR_KERNEL, 35)
        dimmed = cv2.convertScaleAbs(blurred, alpha=0.70, beta=0)
        rgb = cv2.cvtColor(dimmed, cv2.COLOR_BGR2RGB)
        return ImageTk.PhotoImage(Image.fromarray(rgb))

    def _is_camera_covered(self, frame: np.ndarray) -> bool:
        """Detects if the webcam lens is blocked (dark tape, finger, paper, etc.)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(np.mean(gray))
        contrast_std = float(np.std(gray))
        return (
            mean_brightness < COVERED_DARK_THRESHOLD
            or contrast_std < COVERED_FLAT_THRESHOLD
        )

    def show_shield(self, mode: str):
        """Displays or updates the blurred shield with an auto-sized warning card."""
        if self.active_alert_mode == mode:
            return

        # Capture a fresh desktop snapshot only when transitioning from clear -> blurred
        if self.active_alert_mode is None:
            self.photo_ref = self._capture_blurred_desktop()

        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo_ref)

        if mode == "covered":
            title_text = "Please unblock camera to continue"
            sub_text = (
                "The webcam lens appears covered or obstructed.\n"
                "Remove any obstruction from the camera to resume."
            )
            title_color = "#FBBF24"
            border_color = "#F59E0B"
            log_msg = "[ALERT] Camera covered/blocked -> Screen blurred."
        else:
            title_text = "Phone/camera detected"
            sub_text = (
                "Screen content has been hidden to protect sensitive information.\n"
                "Remove the device from view to resume."
            )
            title_color = "#F87171"
            border_color = "#EF4444"
            log_msg = "[ALERT] Phone/camera detected -> Screen blurred."

        # Center coordinates on the primary monitor
        cx = (-VIRTUAL_X) + (PRIMARY_W // 2)
        cy = (-VIRTUAL_Y) + (PRIMARY_H // 2)
        max_text_width = int(PRIMARY_W * 0.70)

        # Render text items first to measure their exact DPI-scaled dimensions
        title_id = self.canvas.create_text(
            cx,
            cy,
            text=title_text,
            fill=title_color,
            font=("Segoe UI", 22, "bold"),
            width=max_text_width,
            justify="center",
            anchor="n",
        )
        sub_id = self.canvas.create_text(
            cx,
            cy,
            text=sub_text,
            fill="#E4E4E7",
            font=("Segoe UI", 12),
            width=max_text_width,
            justify="center",
            anchor="n",
        )

        # Calculate exact rendered heights and stack cleanly around vertical center
        t_box = self.canvas.bbox(title_id)
        s_box = self.canvas.bbox(sub_id)
        title_h = t_box[3] - t_box[1]
        sub_h = s_box[3] - s_box[1]
        line_gap = 16

        top_y = cy - ((title_h + line_gap + sub_h) // 2)
        self.canvas.coords(title_id, cx, top_y)
        self.canvas.coords(sub_id, cx, top_y + title_h + line_gap)

        # Draw background box using the combined bounding box + generous padding
        bx1, by1, bx2, by2 = self.canvas.bbox(title_id, sub_id)
        pad_x = 56
        pad_y = 36

        card_id = self.canvas.create_rectangle(
            bx1 - pad_x,
            by1 - pad_y,
            bx2 + pad_x,
            by2 + pad_y,
            fill="#18181B",
            outline=border_color,
            width=3,
        )
        # Place the card behind the text, but in front of the blurred screenshot
        self.canvas.tag_lower(card_id, title_id)

        self.root.deiconify()
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.active_alert_mode = mode
        print(log_msg)

    def hide_shield(self):
        if self.active_alert_mode is None:
            return
        self.root.withdraw()
        self.active_alert_mode = None
        print("[OK] Area clear -> Screen restored.")

    def _webcam_worker(self):
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("[ERROR] Could not access webcam.")
            self.running = False
            return

        print("[*] Monitoring active. Press Ctrl+C in terminal (or Q in preview) to stop.")

        while self.running:
            ret, frame = cap.read()
            if not ret:
                self.covered_streak += 1
                if self.covered_streak >= COVERED_CONSECUTIVE_FRAMES:
                    self.camera_covered = True
                time.sleep(0.05)
                continue

            # 1. Check if webcam lens is physically covered/obstructed
            if self._is_camera_covered(frame):
                self.covered_streak += 1
                if self.covered_streak >= COVERED_CONSECUTIVE_FRAMES:
                    self.camera_covered = True
                annotated = frame.copy()
                cv2.putText(
                    annotated,
                    "CAMERA OBSTRUCTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 191, 255),
                    2,
                )
            else:
                self.covered_streak = 0
                self.camera_covered = False

                # 2. Run phone/camera object detection
                results = self.model.predict(
                    frame, conf=CONFIDENCE_THRESHOLD, verbose=False
                )
                if len(results[0].boxes) > 0:
                    self.last_detected_time = time.time()
                annotated = results[0].plot()

            if SHOW_WEBCAM_PREVIEW:
                cv2.imshow("Clean-Room Webcam Feed (Press Q to quit)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    self.running = False
                    break

        cap.release()
        cv2.destroyAllWindows()

    def _poll_state(self):
        if not self.running:
            self.root.quit()
            return

        elapsed = time.time() - self.last_detected_time

        if self.camera_covered:
            self.show_shield("covered")
        elif self.last_detected_time > 0 and elapsed < COOLDOWN_SECONDS:
            self.show_shield("device")
        else:
            self.hide_shield()

        self.root.after(100, self._poll_state)

    def run(self):
        worker = threading.Thread(target=self._webcam_worker, daemon=True)
        worker.start()

        self.root.after(100, self._poll_state)
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            print("\n[*] Shutting down...")
        finally:
            self.running = False


if __name__ == "__main__":
    guard = CleanRoomGuard()
    guard.run()