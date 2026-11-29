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
| `data_collection_cmd.py` | Command-line version of the collector |
| `train_model.py` | GUI trainer that compares 4 classifiers and saves `models/asl_model.joblib` |
| `compare_models.py` | Terminal-based version of the model comparison |
| `train_randomforest_pickle.py` | Early Random Forest trainer producing `models/asl_model.pkl` |
| `test_model_joblib.py` | Manual webcam tester for the joblib model |
| `test_randomforest_model_pickle.py` | Manual webcam tester for the pickle model |
| `run_main.py` | Final real-time translator app |
| `data/asl_data.csv` | Collected dataset (1,706 samples) |
| `models/asl_model.joblib` | Winning trained classifier + its name, used by `run_main.py` |
| `models/asl_model.pkl` | Earlier pickle-format Random Forest model |
| `models/hand_landmarker.task` | MediaPipe hand landmark model asset |

## Older iterations

These files show how the project developed. They were renamed in a later commit, so
their **original names are still visible in the Git history**. Use only the three
main scripts above.

| Current file | Original filename | What it was |
| --- | --- | --- |
| `data_collection_cmd.py` | `datacollection_cmd.py` | First command-line data collector (press S to save) |
| `train_randomforest_pickle.py` | `trainmodel(randomforest).py` | First ML prototype using pandas + pickle |
| `test_randomforest_model_pickle.py` | `test_randomforest.py` | Manual webcam tester for the pickle model |
| `compare_models.py` | `trainmodel_joblib.py` | Terminal-based 4-model comparison |
| `test_model_joblib.py` | `test_joblib.py` | Manual webcam tester for the joblib model |

Also removed in later commits: `path_test.py` (originally `import os.py`, a scratch
file used to work out file paths), `Model/` (early Teachable Machine experiment with
`keras_model.h5` and `labels.txt`), and `images/` (sample images from that experiment).

> Note: the older test scripts build **115** features, while the final trainer and
> `run_main.py` both build **123**. They are not compatible with each other — use only
> the main three scripts listed in "Current project files".

## License

Add a license here if you want to share this project publicly.
