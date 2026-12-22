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

## Feature Checklist

### Working Now
- [x] Webcam hand tracking with MediaPipe through `cvzone`
- [x] Tkinter GUI for collecting samples from the camera
- [x] Save, undo, and delete samples, plus auto-record and keyboard shortcuts
- [x] 42 wrist-relative normalized landmark values per sample
- [x] 123 engineered geometric features derived from those landmarks
- [x] Side-by-side comparison of Random Forest, SVM, MLP, and KNN, saving the winner with `joblib`
- [x] Confusion matrix shown for each of the four classifiers after training
- [x] GUI trainer with jitter-noise testing and confidence-based tie-breaking
- [x] Both hands supported by mirroring every sample during training and testing
- [x] 28 trained classes, including M, J, Z, P, Q, Hello, and Okay
- [x] J and Z represented as static hand symbols instead of motion-based signs
- [x] Live prediction with 10-frame smoothing and confidence display
- [x] Sentence builder with add sign, space, backspace, and clear controls
- [x] Autocomplete bar with three matching word suggestions from a 9,966-word list
- [x] Small floating always-on-top countdown popup before keyboard output
- [x] OS-level virtual keyboard output into any active window using `pyautogui`
- [x] Live typing mode (`L`) that types each sign directly into the active window after a steady 15-frame hold (~0.5s), with a debounce lock and camera preview
- [x] `data/` and `models/` directories created automatically if missing
- [x] Earlier scripts preserved in `legacy/` for traceability
- [x] 9,175 labelled samples across 28 classes, with extra samples for lookalike signs (C, R, U, and V)
- [x] Further smooth the typing experience with fewer steps and faster output
- [x] `THEME` color palette dictionaries in the translator and data-collection GUIs
- [x] Tuned hand-detection thresholds and visually smoothed skeleton drawing to reduce camera jitter

### Planned / Not Done Yet
- [ ] Collect data and train models directly from the main app
- [ ] Move camera index, unified theme, and file paths into a config file instead of hard-coding them
- [ ] Support punctuation signs alongside letters and words
- [ ] Add an in-app visual reference legend showing hand shapes for all supported signs
- [ ] Add Text-to-Speech
- [ ] Accept a prediction only if the hand is close enough to that sign's training samples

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
│   └── images/                               #README diagrams, sign legend and GUI screenshots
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
Loads `data/asl_data.csv` and expands each sample from **42** to **123 geometric features** (pairwise distances between the thumb tip, adjacent fingertips, and finger base knuckles). Every sample is also mirrored by flipping its x-coordinates, so the model is trained and tested on **both left and right hands**. It compares four classifiers (**Random Forest**, **SVM**, **MLP Neural Network**, and **K-Nearest Neighbours** with five distance-weighted neighbours), evaluates them against synthetic "hand-shake" jitter noise on the test split, breaks ties using prediction confidence, displays the full per-sign report in the GUI, and saves the winning classifier to `models/asl_model.joblib`.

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

## Roadmap & Project Evolution

### Where It Came From

* **Pre-Phase 1 (Removed): Image Classification Experiment:**  
  The project originally started as an image-based ASL classifier using cropped hand photos and a Google Teachable Machine Keras model (`Model/keras_model.h5`, `Model/labels.txt`, and `images/`). Processing full image pixels proved too laggy and sensitive to background/lighting changes, so the image approach—along with a scratch `path_test.py` file—was removed entirely in favor of 21-point geometric hand landmarks.
---
* **Phase 1: Random Forest + `pickle`:**  
  Built a single Random Forest classifier saved as `models/legacy_asl_model.pkl` using Python's `pickle`.
  * Trainer: `trainmodel(randomforest).py` → renamed to `legacy/train_randomforest(usingpickle).py`
  * Tester: `test_randomforest.py` → renamed to `legacy/test_randomforest(usingpickle).py`
---
* **Phase 2: Switch to `joblib`:**  
  Switched model serialization from `pickle` to `joblib` (`models/asl_model.joblib`), which handles scikit-learn estimators and NumPy arrays much more reliably.
---
* **Phase 3: Multi-Model Comparison:**  
  Instead of assuming Random Forest was optimal, four classifiers (Random Forest, SVM, MLP Neural Network, and KNN) were benchmarked side by side in the terminal and the top performer was saved:
  * Terminal comparison: `trainmodel_joblib.py` → renamed to `legacy/train_multiple.py`
  * Confidence-threshold tester: `test_joblib.py` → renamed to `legacy/test_model_joblib.py`
---
* **Phase 4: Full Transition from CLI to Tkinter GUIs:**  
  Converted all core tools from command-line scripts into matching dark-themed Tkinter GUI applications:
  * `legacy/data_collection_cmd.py` → `data_collection.py` *(live camera collector with auto-record, undo/delete, and shortcuts)*
  * `trainmodel_joblib(bestmodel).py` → `train_model.py` *(GUI model comparison dashboard with jitter-noise testing and confidence tie-breaking)*
  * `legacy/test_model_joblib.py` → `run_main.py` *(real-time translator with 10-frame smoothing and sentence building)*
---
* **Phase 5: Virtual Keyboard Output:**  
  Added OS-level typing to `run_main.py` via `pyautogui`. Pressing <kbd>T</kbd> originally started a 3-second countdown before typing the compiled sentence.
---
* **Phase 6: Dataset and Usability Improvements:**  
  Expanded the dataset to **28 classes**. Added **M** using a consistent tucked-thumb shape so it no longer gets confused with S, N, and T; added **J** and **Z** as static symbols; added **P** and **Q**. Training now mirrors every sample so both hands work. The translator gained three-word autocomplete from a 9,966-word frequency list, and the typing countdown became a small floating always-on-top popup with 5 seconds.
---
* **Phase 7: Tracking and UI Polish:**  
  Added a `THEME` color palette dictionary to the translator and data-collection GUIs. Tuned hand detection thresholds and smoothed the skeleton overlay in `data_collection.py` to cut down on camera jitter. Added more samples for lookalike signs, bringing the dataset to **8,467 samples across 28 classes**, and renamed the old pickle model to `models/legacy_asl_model.pkl` while updating the legacy scripts to match.
---
* **Phase 8: Live Typing:**  
  Added a live typing mode (<kbd>L</kbd>) to `run_main.py`. It shows a compact always-on-top window with the camera feed, counts down 5 seconds so you can focus another application, then types signs as you hold them for 15 consecutive frames (~0.5 seconds). A debounce lock and focus check stop repeated signs and self-typing, and <kbd>L</kbd> or <kbd>Esc</kbd> returns to the full window.
---
### Where It's Going Next
See the [Planned / Not Done Yet](#planned--not-done-yet) checklist in the Feature Checklist above for the current list of unfinished features.

---

## Project Files by Role

### Main Program
| File | Purpose |
| :--- | :--- |
| `run_main.py` | Final real-time translator GUI app with sentence building, autocomplete, keyboard output, and live typing (<kbd>L</kbd>) — the main program you run |

### Data Collection
| File | Purpose |
| :--- | :--- |
| `data_collection.py` | GUI webcam tool that records normalized landmark samples into `data/asl_data.csv` |
| `data/asl_data.csv` | Collected landmark dataset (9,175 samples, 28 classes) |
| `legacy/data_collection_cmd.py` | Original command-line collector that `data_collection.py` evolved from |

### Model Training
| File | Purpose |
| :--- | :--- |
| `train_model.py` | GUI trainer that compares 4 classifiers, mirrors samples for both hands, and saves the winner to `models/asl_model.joblib` |
| `models/asl_model.joblib` | Winning trained classifier (currently K-Nearest Neighbours with 5 distance-weighted neighbours, 28 classes), loaded by `run_main.py` |
| `models/legacy_asl_model.pkl` | Earlier pickle-format Random Forest model kept for reference |
| `legacy/train_multiple.py` | Intermediate terminal-based 4-model comparison script |
| `legacy/train_randomforest(usingpickle).py` | Original Random Forest trainer producing `models/legacy_asl_model.pkl` |

### Testing & Experiments
| File | Purpose |
| :--- | :--- |
| `legacy/test_model_joblib.py` | Intermediate webcam tester that led to `run_main.py` |
| `legacy/test_randomforest(usingpickle).py` | Earliest webcam tester built for the original pickle model |

### Assets & Setup
| File | Purpose |
| :--- | :--- |
| `data/words.txt` | 9,966 common English words used for autocomplete |
| `docs/assets/` | Diagrams, GUI screenshots, and the sign legend chart shown in this README |
| `word_data.py` | Helper that downloads and formats `data/words.txt` |
| `hand_landmarker.task` | Unused MediaPipe hand landmark asset, kept for reference |
| `requirements.txt` | Python package list for environment setup |
| `.gitignore` | Excludes `.venv/`, `__pycache__/`, and temporary files from Git |
| `README.md` | Project documentation |

---

## Sign Legend

The model reads **static hand shapes**. Hold each shape steady in front of the camera with your wrist visible and your hand roughly upright. **J** and **Z** use fixed symbols in this project instead of the moving ASL versions.

<p align="center">
  <img src="docs/assets/sign_legend.png" alt="Recorded landmark sample for each of the 28 supported sign classes" width="860">
</p>
<p align="center"><em>One recorded landmark sample for each of the 28 supported classes.</em></p>

| Sign      | How to make it                                                                                                |
| :-------- | :------------------------------------------------------------------------------------------------------------ |
| **A**     | Closed fist with the thumb resting on the side of the index finger.                                           |
| **B**     | Flat hand, fingers together and pointing up, thumb folded across the palm.                                    |
| **C**     | Curve the hand sideways like a "C"; thumb and fingers form an open arc.                                       |
| **D**     | Index finger up, other fingers curled; thumb touches the curled middle and ring fingertips to make a circle.  |
| **E**     | Fingers curled down, thumb lies across the front of the fingers with fingertips resting on it.                |
| **F**     | Thumb and index finger touching in a circle, other three fingers extended upward.                             |
| **G**     | Index finger and thumb extended sideways; other fingers curled into the palm.                                 |
| **H**     | Index and middle fingers extended sideways together; thumb tucked, other fingers curled.                      |
| **I**     | Pinky finger up, other fingers curled, thumb resting across them.                                             |
| **J**     | Static J symbol: same as I, just tilted                                                                       |
| **K**     | Index and middle fingers up, thumb tucked between the middle and ring fingers.                                |
| **L**     | Index finger up and thumb out to the side forming an "L"; other fingers curled.                               |
| **M**     | Closed fist with the thumb tucked **inside** the fingers and palm, so it is mostly hidden from the camera.    |
| **N**     | Closed fist with the thumb tucked **between the index and middle fingers**, hidden inside the fist.           |
| **O**     | All fingers and thumb curved so the fingertips meet the thumb, forming an "O".                                |
| **P**     | Like K but pointing downward: index and middle fingers down, thumb between them.                              |
| **Q**     | Like G but pointing downward: index finger and thumb down, other fingers curled.                              |
| **R**     | Cross the index finger over the middle finger, thumb tucked across the remaining fingers.                     |
| **S**     | Closed fist with the thumb wrapped **over the outside/front** of the curled fingers, clearly visible.         |
| **T**     | Closed fist with the thumb between the index and middle fingers, resting more visibly against the index side. |
| **U**     | Index and middle fingers up and touching, thumb tucked across the other fingers.                              |
| **V**     | Index and middle fingers up and spread into a "V", thumb tucked.                                              |
| **W**     | Index, middle, and ring fingers up and spread, thumb tucked.                                                  |
| **X**     | Index finger bent like a hook, other fingers curled, thumb tucked.                                            |
| **Y**     | Thumb and pinky extended, other fingers curled into the fist.                                                 |
| **Z**     | Static Z symbol: D shape, index finger held out outwards, and kept still; no drawing motion.                  |
| **Hello** | Open hand with fingers spread, held upright toward the camera (a wave also works).                            |
| **Okay**  | Thumb and index finger touching in a circle, other three fingers open and up.                                 |
