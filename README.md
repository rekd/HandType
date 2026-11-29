# HandType — Sign Recognition System

A real-time **American Sign Language (ASL) sign recognition** app built with a webcam,
MediaPipe hand landmarks, and scikit-learn classifiers. It detects the sign you make,
builds up a sentence, and can type it into any other window on your computer.

## Folder structure

```
data/     the dataset (asl_data.csv)
models/   trained model files (asl_model.joblib, asl_model.pkl, hand_landmarker.task)
root      all Python scripts, README.md, requirements.txt
```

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

## Current project files

| File | Purpose |
| --- | --- |
| `data_collection.py` | GUI webcam tool that records landmark samples into `data/asl_data.csv` |
| `data_collection_cmd.py` | Original command-line collector — the version `data_collection.py` grew from |
| `train_model.py` | GUI trainer that compares 4 classifiers and saves `models/asl_model.joblib` |
| `compare_models.py` | Intermediate terminal-based 4-model comparison, between the pickle trainer and the GUI trainer |
| `train_randomforest_pickle.py` | Original trainer that `train_model.py` grew from, producing `models/asl_model.pkl` |
| `test_model_joblib.py` | Intermediate webcam tester — one of the steps that led to `run_main.py` |
| `test_randomforest_model_pickle.py` | Earliest webcam tester, for the original pickle model |
| `run_main.py` | Final real-time translator app |
| `data/asl_data.csv` | Collected dataset (1,706 samples) |
| `models/asl_model.joblib` | Winning trained classifier + its name, used by `run_main.py` |
| `models/asl_model.pkl` | Earlier pickle-format Random Forest model |
| `models/hand_landmarker.task` | MediaPipe hand landmark model asset |

## How the project evolved

Each final script grew out of earlier versions. The intermediate files are kept here
so the development can be traced; their original filenames are also visible in the
Git history. Use only the three main scripts for real work.

### Data collection
`datacollection_cmd.py` → `data_collection.py`

The first collector was command-line only (type a letter, press **S** to save). That
version is preserved as `data_collection_cmd.py`. It became the Tkinter GUI app
`data_collection.py` with auto-record, undo/delete, and keyboard shortcuts.

### Model training
`trainmodel(randomforest).py` → `train_randomforest_pickle.py` → `trainmodel_joblib.py` → `compare_models.py` → `trainmodel_joblib(bestmodel).py` → `train_model.py`

The original trainer used pandas + Random Forest and saved a pickle file. It was
rebuilt around joblib to compare four classifiers in the terminal, and finally became
the GUI trainer `train_model.py` with jitter-noise testing and confidence-based winner
selection. `models/asl_model.pkl` is the artifact of the first stage;
`models/asl_model.joblib` is the artifact of the final stage.

### Testing → the final app
`test_randomforest.py` → `test_randomforest_model_pickle.py` → `test_joblib.py` → `test_model_joblib.py` → `run_main.py`

The pickle-model tester was rebuilt for the joblib model (adding a confidence
threshold), then grew into the full real-time translator `run_main.py` with live
prediction smoothing, sentence building, and typing to the keyboard.

### Removed entirely
`path_test.py` (originally `import os.py`, a scratch file used to work out file paths),
`Model/` (early Teachable Machine experiment with `keras_model.h5` and `labels.txt`),
and `images/` (sample images from that experiment).

> Note: the pickle-era scripts build **115** features, while the joblib-era scripts
> (`train_model.py` and `run_main.py`) build **123**. They are not compatible with each
> other — use only `data_collection.py`, `train_model.py`, and `run_main.py`.

## License

Add a license here if you want to share this project publicly.
