# HandType 
![Python](https://img.shields.io/badge/Python-3.12-blue)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand_Landmarks-00e5ff)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML_Classifiers-f0ad4e)
![GUI](https://img.shields.io/badge/GUI-Tkinter-5cb85c)

A real-time **American Sign Language (ASL) recognition** app built with a webcam, MediaPipe hand landmarks, and scikit-learn classifiers. It detects the sign you make, compiles signs into words and sentences, and can type the result directly into any window on your computer.

---

## Live Demo

https://github.com/user-attachments/assets/089654f2-7c2e-4071-9742-48ea354b4cd1

*Live typing mode: signs are held briefly and typed directly into another application.*

---

## Features

- Webcam hand tracking with MediaPipe and `cvzone`
- Tkinter GUIs for data collection, training and comparison, and live translation
- 42 wrist-relative landmark values expanded to 123 engineered geometric features per sample, with left/right hand mirroring
- Random Forest, SVM, MLP, and distance-weighted KNN comparison (k=7), saving the winner to `models/asl_model.joblib`
- 28 static sign classes trained on 9,175 labelled samples
- Sentence builder, three-word autocomplete, keyboard output, and live typing mode (`L`)

See the [full feature checklist](docs/FEATURES.md) for completed and planned work.

---

## Directory Map

```text
HandType/
│
├── data/
│   ├── asl_data.csv                          #9,175 labelled samples across 28 classes
│   └── words.txt                             #9,966 common English words for autocomplete
│
├── models/
│   ├── asl_model.joblib                      #active model loaded by run_main.py
│   └── legacy_asl_model.pkl                  #old pickle model, kept for reference
│
├── docs/
│   ├── assets/                               #README diagrams, sign legend chart and GUI screenshots
│   ├── FEATURES.md                           #feature checklist and planned work
│   ├── FILES.md                              #project files by role
│   ├── ROADMAP.md                            #project evolution history
│   └── SIGN_LEGEND.md                        #sign chart and hand-shape instructions
│
├── legacy/                                   #older versions kept so project evolution is traceable
│   ├── data_collection_cmd.py                #CLI collector before the Tkinter GUI
│   ├── train_randomforest(usingpickle).py    #first trainer (Random Forest + pickle)
│   ├── train_multiple.py                     #4-model comparison in the terminal
│   ├── test_model_joblib.py                  #webcam tester for the joblib model
│   └── test_randomforest(usingpickle).py     #webcam tester for the pickle model
│
├── data_collection.py                        #step 1: collect landmark samples
├── train_model.py                            #step 2: train & compare classifiers
├── run_main.py                               #step 3: run the real-time translator app
├── word_data.py                              #helper: downloads and formats data/words.txt
├── hand_landmarker.task                      #unused MediaPipe asset, kept for reference
├── requirements.txt
├── .gitignore
└── README.md
```

> **Important:** Everything inside `legacy/` is archival. Use only `data_collection.py`, `train_model.py`, and `run_main.py`; `word_data.py` is a helper imported by `run_main.py`.  
> The older pickle-era scripts generate **115 features**, whereas the current joblib-era scripts (`train_model.py` and `run_main.py`) generate **123 features**—they are not compatible with each other.

---

## Diagrams

<p align="center">
  <img src="docs/assets/runtime_data_path.png" alt="HandType run-time data path diagram" width="440">
</p>
<p align="center"><em>Run-time data path of HandType.</em></p>

<p align="center">
  <img src="docs/assets/mediapipe_hand_landmarks.png" alt="The 21 MediaPipe hand landmark indices" width="420">
</p>
<p align="center"><em>The 21 MediaPipe hand landmark indices used to build each sample.</em></p>

<p align="center">
  <img src="docs/assets/software_pipeline.png" alt="Software pipeline of the project files" width="440">
</p>
<p align="center"><em>Software pipeline across <code>data_collection.py</code>, <code>train_model.py</code>, and <code>run_main.py</code>.</em></p>

---

## How It Works (3 Steps)

### 1. Collect Data -> `data_collection.py`
Opens a maximized Tkinter GUI with a live webcam feed. Enter a letter or word label, then press <kbd>S</kbd> (or click **Save Sample**) to record a sample. Each sample converts the 21 MediaPipe hand landmarks into 42 wrist-relative, scale-invariant coordinates and appends them as a row in `data/asl_data.csv`. Hand detection uses 0.7 confidence thresholds, and the on-screen skeleton is smoothed across frames with display-only averaged coordinates while the saved landmarks stay raw. Letters that need motion in standard ASL, such as **J** and **Z**, are represented here as static hand symbols. You can also toggle **Auto-Record** to capture samples continuously. GUI colors come from a `THEME` dictionary defined in the script.

* **Shortcuts:** <kbd>Enter</kbd> = set active letter · <kbd>S</kbd> = save sample · <kbd>Backspace</kbd> = undo last sample · <kbd>Delete</kbd> = delete all samples for active letter · <kbd>Esc</kbd> = quit

### 2. Train a Model -> `train_model.py`
Loads `data/asl_data.csv` and expands each sample from **42** to **123 geometric features** (pairwise distances between the thumb tip, adjacent fingertips, and finger base knuckles). Every sample is also mirrored by flipping its x-coordinates, so the model is trained and tested on **both left and right hands**. It compares four classifiers (**Random Forest**, **SVM**, **MLP Neural Network**, and **K-Nearest Neighbours** with seven distance-weighted neighbours), evaluates them against synthetic "hand-shake" jitter noise on the test split, breaks ties using prediction confidence, displays the full per-sign report in the GUI, and saves the winning classifier to `models/asl_model.joblib`.

* **Shortcuts:** <kbd>Enter</kbd> = train models · <kbd>Esc</kbd> = quit

### 3. Run the Translator -> `run_main.py`
Loads `models/asl_model.joblib`, predicts your sign live from the webcam, smooths predictions over a 10-frame rolling window to prevent flickering, and displays live confidence percentages. Build words and sentences inside the app. A bottom bar suggests up to three matching words from `data/words.txt`, which you can accept with <kbd>1</kbd>, <kbd>2</kbd>, or <kbd>3</kbd>. Press <kbd>T</kbd> to start a 5-second countdown inside a small floating popup; the app then types the compiled text into any open application and restores its normal window.

Live typing runs from a small always-on-top window that keeps the camera preview visible. Press <kbd>L</kbd> to start a 5-second countdown, click your target application, and then hold a sign steady: after 15 consecutive frames (about 0.5 seconds at 30 FPS) the new sign is typed into the active window using the same spacing rules as the Add button. A debounce lock prevents the same sign from repeating until the hand resets (leaves the camera view), and the app never types into its own window. Press <kbd>L</kbd> or <kbd>Esc</kbd> to stop live typing and restore the full window.

* **Shortcuts:** <kbd>Enter</kbd> / <kbd>S</kbd> = add detected sign · <kbd>Space</kbd> = add space · <kbd>Backspace</kbd> = delete last character · <kbd>Delete</kbd> = clear all · <kbd>1</kbd>/<kbd>2</kbd>/<kbd>3</kbd> = accept word suggestion · <kbd>T</kbd> = type to keyboard · <kbd>L</kbd> = start/stop live typing · <kbd>Esc</kbd> = quit (or stop live typing)

---

## Program Visuals

<p align="center">
  <img src="docs/assets/data_collection_gui.png" alt="Data collection GUI" width="820">
</p>
<p align="center"><em>Data collection interface (<code>data_collection.py</code>).</em></p>

<p align="center">
  <img src="docs/assets/model_training_gui.png" alt="Model training and comparison GUI" width="820">
</p>
<p align="center"><em>Model training and comparison interface (<code>train_model.py</code>).</em></p>

<p align="center">
  <img src="docs/assets/live_translator_gui.png" alt="Live recognition and typing GUI" width="820">
</p>
<p align="center"><em>Live recognition and typing interface (<code>run_main.py</code>).</em></p>

---

## Requirements

* **Python 3.12** recommended *(developed and tested on Python 3.12.0)*
* **Webcam**
* **Windows or Linux**
  * Windows automatically uses `cv2.CAP_DSHOW` for faster, more reliable camera startup.
  * On Linux, Tkinter may need to be installed separately:
    ```bash
    sudo apt install python3-tk
    ```
* **Internet connection only if `data/words.txt` is missing** — the app then downloads the word list automatically and falls back to a small built-in list if the download fails. The word list is already included in the repository.

---

## Setup & Usage

### 1. Create a virtual environment and install dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the pipeline from the project root

```bash
python data_collection.py
python train_model.py
python run_main.py
```

If `data/words.txt` is missing, it is downloaded automatically on first run. To refresh it manually, run:

```bash
python word_data.py
```

---

## Documentation

- [Feature Checklist](docs/FEATURES.md) — completed features and planned work
- [Sign Legend](docs/SIGN_LEGEND.md) — visual chart and instructions for all 28 signs
- [Project Files by Role](docs/FILES.md) — what each script, model, and asset does
- [Roadmap & Project Evolution](docs/ROADMAP.md) — how the project developed

[Back to top](#handtype)
