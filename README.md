# Random Scripts Repository

A collection of various scripts, experiments, and miscellaneous code.

## Projects

### 🧮 Aspens Calculator (`aspens-calculator/`)
- **Purpose**: Computer vision scripts likely for tile or board analysis.
- **Key Tools**: `opencv-python`, `numpy`.
- **Contents**: 
  - Several versions of a calculator (`calc_v*.py`)
  - `training.py` and `training-v2.py` for model training/data collection.
  - `tile-finder.py` for image analysis.

### 🦕 Dino Gen (`dino-gen/`)
- **Purpose**: QR code stitching and image processing, including a Streamlit app.
- **Key Tools**: `streamlit`, `opencv-python`, `pyzbar`.
- **Contents**:
  - `dino_app.py`: Streamlit-based application.
  - `qr_auto_stitch.py`, `qr_manual.py`, `qr_sticter.py`: Tools for QR code processing.

### 🍎 New Fruit (`new-fruit/`)
- **Purpose**: A static web page showcasing fruit/meat hybrids.
- **Key Tools**: HTML, CSS, assets (images and audio).
- **Contents**:
  - `index.html`: The main page.
  - Various image assets like `apple_steak.png` and `banana_sausage.png`.

### 📞 Tattle Phone (`tattle-phone/`)
- **Purpose**: A 3D-printed, toddler-proof 90s-style handset that records "tattles" and uploads them to Google Drive.
- **Key Tools**: ESP32-S3 (Arduino), custom KiCad PCB, Google Apps Script.
- **Contents**:
  - `README.md`: Full design doc (architecture, BOM, power, PCB, enclosure, build plan).
  - `firmware/tattle_phone/`: Record/upload firmware.
  - `cloud/drive_upload.gs`: Drive upload receiver with email notification.

### ⛷️ Ski Call (`ski-call/`)
- **Purpose**: On-demand call on where to ski for the day: Eldora, Winter Park, Copper, A-Basin or a backcountry tour.
- **Key Tools**: Node, Playwright, Claude Code skill (`/ski`).
- **Contents**:
  - `collect.js`: Pulls resort reports, NWS forecasts, SNOTEL snowpack, CAIC avalanche danger and field reports, and Ikon Base access into `facts.json`.
  - `call.json`: The pick for your times and kind of day, with a line on each place (rewritten on each run).
  - `index.html`: The charts. An overview with a tab for each place, then terrain, weather, snow, backcountry and numbers.

## Setup

### Python Dependencies
To install the necessary Python libraries:

```bash
pip install -r requirements.txt
```

Note: `pyzbar` may require additional system-level libraries (e.g., `libzbar-dev` on Linux or `zbar` via Homebrew on macOS).

## Contributing
Feel free to add your own random scripts or improve existing ones!
