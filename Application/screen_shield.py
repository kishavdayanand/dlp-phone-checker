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
CONFIDENCE_THRESHOLD = 0.45     # Lower to 0.35 if lighting is dim; raise to 0.60 to reduce false alarms
COOLDOWN_SECONDS = 2.5          # Keep screen blurred for 2.5s after the device leaves the frame
BLUR_KERNEL = (99, 99)          # Must be odd numbers; larger = heavier blur
SHOW_WEBCAM_PREVIEW = True      # Set to False for silent background operation
CAMERA_INDEX = 0                # 0 is default built-in/USB webcam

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
        self.is_shield_visible = False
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

    def show_shield(self):
        if self.is_shield_visible:
            return

        self.photo_ref = self._capture_blurred_desktop()
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo_ref)

        # Center the warning card on the primary monitor (avoids splitting across dual monitors)
        cx = (-VIRTUAL_X) + (PRIMARY_W // 2)
        cy = (-VIRTUAL_Y) + (PRIMARY_H // 2)
        card_w, card_h = 560, 200

        # Warning card background and red accent border
        self.canvas.create_rectangle(
            cx - card_w // 2,
            cy - card_h // 2,
            cx + card_w // 2,
            cy + card_h // 2,
            fill="#18181B",
            outline="#EF4444",
            width=3,
        )
        self.canvas.create_text(
            cx,
            cy - 32,
            text="Phone/camera detected",
            fill="#F87171",
            font=("Segoe UI", 24, "bold"),
        )
        self.canvas.create_text(
            cx,
            cy + 24,
            text="Screen content has been hidden to protect sensitive information.\nRemove the device from view to resume.",
            fill="#E4E4E7",
            font=("Segoe UI", 12),
            justify="center",
        )

        self.root.deiconify()
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.is_shield_visible = True
        print("[ALERT] Phone/camera detected -> Screen blurred.")

    def hide_shield(self):
        if not self.is_shield_visible:
            return
        self.root.withdraw()
        self.is_shield_visible = False
        print("[OK] Area clear -> Screen restored.")

    def _webcam_worker(self):
        # CAP_DSHOW initializes webcams significantly faster on Windows
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("[ERROR] Could not access webcam.")
            self.running = False
            return

        print("[*] Monitoring active. Press Ctrl+C in terminal (or Q in preview) to stop.")

        while self.running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            results = self.model.predict(
                frame, conf=CONFIDENCE_THRESHOLD, verbose=False
            )
            boxes = results[0].boxes

            if len(boxes) > 0:
                self.last_detected_time = time.time()

            if SHOW_WEBCAM_PREVIEW:
                annotated = results[0].plot()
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
        if self.last_detected_time > 0 and elapsed < COOLDOWN_SECONDS:
            self.show_shield()
        else:
            self.hide_shield()

        # Re-check every 100ms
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
