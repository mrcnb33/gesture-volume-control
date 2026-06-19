# 🤌 Gesture-Based Volume Control

Control your Windows system volume in real-time using hand gestures captured via webcam. Pinch your thumb and index finger together to lower volume, spread them apart to raise it.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hands-orange)
![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey?logo=windows)

---

## ✨ Features

| Feature | Description |
|---|---|
| **Real-time hand tracking** | MediaPipe Hands detects 21 landmarks at 20+ FPS |
| **Smooth volume control** | Exponential smoothing prevents jittery jumps |
| **Gesture lock** | Volume only changes when *exactly* thumb + index are raised |
| **Calibration mode** | Press `C` to calibrate min/max finger distance for your hand |
| **Mute toggle** | Press `M` to mute/unmute instantly |
| **Multi-hand detection** | Detects up to 2 hands (controls with the primary hand) |
| **Visual HUD** | Volume bar, percentage, FPS counter, and gesture status overlay |

---

## 🛠️ Tech Stack

- **Python 3.8+**
- **OpenCV** — Video capture and frame rendering
- **MediaPipe** — Hand landmark detection
- **Pycaw** — Windows audio endpoint control
- **NumPy** — Distance mapping and interpolation

---

## 📦 Installation

### Prerequisites

- Python 3.8 or higher installed ([python.org](https://www.python.org/downloads/))
- A working webcam
- Windows 10/11 (Pycaw is Windows-only)

### Steps

```bash
# 1. Clone or download this repository
git clone https://github.com/your-username/gesture-volume-control.git
cd gesture-volume-control

# 2. (Recommended) Create a virtual environment
python -m venv venv
venv\Scripts\activate      # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

```bash
python main.py
```

### Keyboard Controls

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit the application |
| `C` | Enter calibration mode |
| `M` | Toggle mute / unmute |
| `R` | Reset calibration to defaults |

### How It Works

1. **Raise only your thumb and index finger** (other fingers folded) to activate volume control.
2. **Spread** thumb and index finger apart → volume **increases**.
3. **Pinch** them together → volume **decreases**.
4. Fold all fingers or raise extra fingers → gesture **locks** (volume stays unchanged).

### Calibration Mode

Press `C` to enter calibration:

1. **Pinch** your fingers as close as you want for 0% volume → press `SPACE` (3 samples).
2. **Spread** your fingers as wide as you want for 100% volume → press `SPACE` (3 samples).
3. The app averages your samples and uses the new range.
4. Press `R` anytime to reset to defaults.

---

## 🏗️ Project Structure

```
gesture-volume-control/
├── main.py               # Application entry point and UI rendering
├── hand_detector.py      # HandDetector class (MediaPipe wrapper)
├── volume_controller.py  # VolumeController class (Pycaw wrapper)
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

### Architecture

```
┌─────────────┐    landmarks    ┌──────────────────┐
│   Webcam    │───────────────▶│  HandDetector     │
│  (OpenCV)   │                │  (MediaPipe)      │
└─────────────┘                └────────┬─────────┘
                                        │ finger tips
                                        ▼
                               ┌──────────────────┐
                               │  Main Loop        │
                               │  - Distance calc  │
                               │  - Gesture lock   │
                               │  - UI rendering   │
                               └────────┬─────────┘
                                        │ volume %
                                        ▼
                               ┌──────────────────┐
                               │ VolumeController  │
                               │  (Pycaw)          │
                               │  - Smoothing      │
                               │  - dB mapping     │
                               └──────────────────┘
```

---

## 📊 Performance

- Targets **20+ FPS** on most hardware
- MediaPipe model complexity is set to default (lite) for speed
- Exponential smoothing factor of `0.35` balances responsiveness and stability

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| Camera not opening | Try changing `CAMERA_INDEX` in `main.py` (0, 1, 2…) |
| Low FPS | Reduce `FRAME_WIDTH` / `FRAME_HEIGHT` or close other apps |
| Volume not changing | Ensure only thumb + index are raised (gesture lock) |
| `pycaw` import error | Run `pip install pycaw comtypes` — Windows only |
| MediaPipe crash | Update: `pip install --upgrade mediapipe` |

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 🙏 Acknowledgements

- [MediaPipe](https://mediapipe.dev/) by Google
- [Pycaw](https://github.com/AndreMiras/pycaw) by André Miras
- [OpenCV](https://opencv.org/)

---

*Built with ❤️ as a computer vision portfolio project.*
