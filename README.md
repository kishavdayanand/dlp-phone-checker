# Webcam Physical DLP Prototype (Phone & Camera Detector)

A lightweight Windows Python prototype that uses a standard webcam and local computer vision to detect smartphones, standalone cameras, or an obstructed lens—instantly blurring the desktop behind a warning overlay to deter screen-photo data leaks.

---

## What It Does

* **Phone & Camera Detection:** Uses open-vocabulary object detection (`YOLOWorld`) to spot smartphones and cameras in real time, immediately capturing and blurring all connected monitors behind a DPI-aware warning card.
* **Covered-Lens Detection:** Monitors frame brightness and contrast to detect if the webcam is covered with tape, paper, or a finger, locking the screen with a *"Please unblock camera to continue"* prompt.
* **100% Local Inference:** All frames are processed locally on the endpoint—no video or telemetry is sent to external APIs.

## Repository Contents

* **`screen_shield.py`** — Full prototype including webcam detection, multi-monitor desktop blur, and lens obstruction checks.
* **`detection_preview.py`** — Detection-only feed with bounding boxes (no screen blur), useful for testing camera angles and confidence thresholds.

---

## Quick Start (Windows)

1. **Clone the repository:**
   ```bash
   git clone (https://github.com/kishavdayanand/dlp-phone-checker.git)
   cd dlp-phone-checker
   ```

2. **Install dependencies:**
   ```bash
   python -m pip install -r requirements.txt
   ```

3. **Run the full screen shield:**
   ```bash
   python screen_shield.py
   ```
   *(On first run, `ultralytics` will automatically download the ~25 MB `yolov8s-worldv2.pt` weights file. Press **`Q`** in the preview window or **`Ctrl + C`** in the terminal to exit.)*

---

## Key Configuration Options

Adjust the constants at the top of `screen_shield.py` to tune behavior for your lighting and hardware:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `CONFIDENCE_THRESHOLD` | `0.45` | Detection sensitivity (`0.35` for dim rooms, `0.60` to reduce false positives) |
| `COOLDOWN_SECONDS` | `2.5` | Seconds the screen stays blurred after a phone leaves the frame |
| `SHOW_WEBCAM_PREVIEW` | `True` | Set to `False` to hide the live OpenCV preview window |
| `COVERED_DARK_THRESHOLD` | `18.0` | Brightness threshold for detecting a dark/covered lens |
| `COVERED_FLAT_THRESHOLD` | `8.0` | Contrast threshold for detecting a finger or paper over the lens |

---

## Prototype Limitations

This is a proof-of-concept deterrent, not a production endpoint agent:
* **Field of view:** Cannot detect devices held outside the webcam's viewing angle or covert pinhole cameras.
* **OS lockdown:** A production deployment would require Windows Assigned Access / kiosk policies or low-level keyboard hooks to prevent dismissing the overlay via `Alt+Tab` or Task Manager.
* **Performance:** Runs on CPU out of the box; swapping `YOLOWorld` for `yolov8n.pt` increases frame rates on older office hardware.

## License

MIT
