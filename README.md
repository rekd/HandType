# HandType — Sign Recognition System

A real-time **American Sign Language (ASL) sign recognition** app built with a webcam,
MediaPipe hand landmarks, and scikit-learn classifiers. It detects the sign you make,
builds up a sentence, and can type it into any other window on your computer.

## Directory map

```
HandType/
│
├── data/
│   └── asl_data.csv                samples written by data_collection.py
│
├── models/
│   ├── asl_model.joblib            the model run_main.py loads
│   ├── asl_model.pkl               old pickle model, kept for reference
│   └── hand_landmarker.task        MediaPipe hand model
│
├── legacy/                         old versions, kept so the changes are traceable
│   ├── data_collection_cmd.py      collector before the GUI
│   ├── train_randomforest(usingpickle).py   first trainer
│   ├── train_multiple.py           four-model comparison in the terminal
│   ├── test_model_joblib.py        webcam test for the joblib model
│   └── test_randomforest(usingpickle).py    webcam test for the pickle model
│
├── data_collection.py              collect samples
├── train_model.py                  train the model
├── run_main.py                     the app
├── requirements.txt
├── .gitignore
└── README.md
```

Anything in `legacy/` is old. The three `.py` files at the top level are the ones to use.

## How it works (3 steps)

### 1. Collect data — `data_collection.py`
Opens a Tkinter GUI with the live webcam feed. Type a letter, then press **S** (or click
*Save Sample*) to store one sample. Each sample is the 21 MediaPipe hand landmarks
normalized relative to the wrist into **42 numbers**, saved as a row in
`data/asl_data.csv`.

Shortcuts: **Enter** = set letter · **S** = save sample · **Backspace** = undo last ·
**Delete** = delete all samples for the active letter · **Esc** = quit.
There is also an *Auto-Record* button for saving samples continuously.

### 2. Train a model — `train_model.py`
Loads `data/asl_data.csv` and expands each sample from 42 to **123 geometric features**
(distances between the thumb, fingertips, and knuckles). It then compares four
classifiers — Random Forest, SVM, MLP Neural Network, and K-Nearest Neighbours —
adds a small amount of random "hand shake" noise to the test set, and saves the
winning model plus its name into `models/asl_model.joblib`. Results appear in the GUI window.

### 3. Run the translator — `run_main.py`
Loads `models/asl_model.joblib`, predicts your sign live from the webcam, smooths the
prediction over the last 10 frames to stop flickering, and shows a confidence
percentage. Use the buttons to build a sentence, then press **T** to type it into
whatever window you click on after a 3-second countdown.

Shortcuts: **Enter / S** = add detected sign · **Space** = add space ·
**Backspace** = delete last character · **Delete** = clear all ·
**T** = type to keyboard · **Esc** = quit.

## Requirements

- **Python 3.12** recommended (the project was developed with Python 3.12.0)
- A webcam
- Windows or Linux — Windows uses `CAP_DSHOW` for a faster, more reliable camera
- On Linux, Tkinter may need installing separately: `sudo apt install python3-tk`

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Linux/macOS, activate with `source .venv/bin/activate` instead.

## Usage

Run these from the project root, in order:

```powershell
python data_collection.py
python train_model.py
python run_main.py
```

## Project files by role

### Main program
| File | Purpose |
| --- | --- |
| `run_main.py` | Final real-time translator app — the program you actually run |

### Data collection
| File | Purpose |
| --- | --- |
| `data_collection.py` | GUI webcam tool that records landmark samples into `data/asl_data.csv` |
| `legacy/data_collection_cmd.py` | Original command-line collector — the version `data_collection.py` grew from |
| `data/asl_data.csv` | Collected dataset (1,706 samples) |

### Model training
| File | Purpose |
| --- | --- |
| `train_model.py` | GUI trainer that compares 4 classifiers and saves `models/asl_model.joblib` |
| `legacy/train_multiple.py` | Intermediate terminal-based 4-model comparison, between the pickle trainer and the GUI trainer |
| `legacy/train_randomforest(usingpickle).py` | Original trainer that `train_model.py` grew from, producing `models/asl_model.pkl` |
| `models/asl_model.joblib` | Winning trained classifier + its name, used by `run_main.py` |
| `models/asl_model.pkl` | Earlier pickle-format Random Forest model |

### Testing / experiments
| File | Purpose |
| --- | --- |
| `legacy/test_model_joblib.py` | Intermediate webcam tester — one of the steps that led to `run_main.py` |
| `legacy/test_randomforest(usingpickle).py` | Earliest webcam tester, for the original pickle model |

### Assets & setup
| File | Purpose |
| --- | --- |
| `models/hand_landmarker.task` | MediaPipe hand landmark model asset |
| `README.md` | This documentation |
| `requirements.txt` | Python package list for setup |
| `.gitignore` | Keeps `.venv/`, caches, and unused files out of Git |

## How the project evolved

Each final script grew out of earlier versions. The intermediate files are kept here
so the development can be traced; their original filenames are also visible in the
Git history. Use only the three main scripts for real work.

### Phase 1 — only Random Forest, saved with pickle
At first there was a single classifier: Random Forest, stored as `models/asl_model.pkl`
using Python's `pickle`.
- Trainer: `trainmodel(randomforest).py` → renamed `train_randomforest(usingpickle).py`
- Tester: `test_randomforest.py` → renamed `test_randomforest(usingpickle).py`

### Phase 2 — switch to joblib
The model format was changed from pickle to joblib, which handles scikit-learn objects
better. The model became `models/asl_model.joblib`.

### Phase 3 — compare several models and keep the best
Instead of assuming Random Forest was the best choice, four classifiers — Random
Forest, SVM, MLP Neural Network, and K-Nearest Neighbours — were run side by side,
scored, and the winner was saved. This was experimentation/testing:
- Terminal comparison: `trainmodel_joblib.py` → renamed `train_multiple.py`
- Tester with confidence threshold: `test_joblib.py` → renamed `test_model_joblib.py`

These `test_*` and `train_multiple.py` files exist to try out and evaluate models.
They are **not** the finished application.

### Phase 4 — every newest script moves from command line to a Tkinter GUI
When the final versions were written, all of them were converted from command-line
programs into Tkinter GUI applications:
- `datacollection_cmd.py` → `data_collection.py` — GUI collector with a live camera
  feed, auto-record, undo/delete, and keyboard shortcuts
- `trainmodel_joblib(bestmodel).py` → `train_model.py` — GUI trainer that shows model
  results in a text box, with jitter-noise testing and confidence-based winner selection
- `test_model_joblib.py` → `run_main.py` — the GUI real-time translator

`run_main.py` is the **main program**: it loads the winning model from
`models/asl_model.joblib`, smooths live predictions over 10 frames, and builds a sentence.

### Phase 5 — text as keyboard input
After the GUI build of `run_main.py` was working, a new feature was added: **typing the
compiled text as real keyboard input**. With `pyautogui`, pressing **T** starts a
3-second countdown (so you can click the window you want to type into) and then types
the compiled sentence character by character into any application.

### Removed entirely
`path_test.py` (originally `import os.py`, a scratch file used to work out file paths),
`Model/` (early Teachable Machine experiment with `keras_model.h5` and `labels.txt`),
and `images/` (sample images from that experiment).

> Note: the pickle-era scripts build **115** features, while the joblib-era scripts
> (`train_model.py` and `run_main.py`) build **123**. They are not compatible with each
> other — use only `data_collection.py`, `train_model.py`, and `run_main.py`.

## Roadmap

What comes next, roughly in this order:

1. Collect more samples and add punctuation signs.
2. Move the camera index and file paths into a config file.
3. Make typing to keyboard quicker and less awkward.
4. Add a visual legend of every sign, opened with a button in the app.
5. Fold collecting, training and running into one app.

## Feature checklist

Working now:

- [x] Webcam hand tracking with MediaPipe through cvzone
- [x] Tkinter GUI for collecting samples from the camera
- [x] Save, undo and delete samples, plus auto-record and keyboard shortcuts
- [x] 42 wrist-relative landmark values per sample
- [x] 123 engineered features from those landmarks
- [x] Compare Random Forest, SVM, MLP and KNN, save the winner with joblib
- [x] GUI trainer with jitter-noise testing and confidence-based winner
- [x] Live prediction with 10-frame smoothing and confidence display
- [x] Build a sentence from signs, with space, backspace and clear
- [x] Type the compiled text into another window using pyautogui
- [x] `data/` and `models/` folders, created automatically if missing
- [x] Old scripts kept in `legacy/`

Not done yet:

- [ ] More samples in `data/asl_data.csv`, especially for weak signs
- [ ] Better typing experience — fewer steps and more reliable output
- [ ] Collect, train and run from a single app
- [ ] Camera index and file paths in a config file instead of hard-coded
- [ ] Punctuation signs alongside letters
- [ ] Visual legend of hand shapes for all signs, opened with a button in the app
