# Roadmap & Project Evolution

## Where It Came From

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

## Where It's Going Next
See the [Planned / Not Done Yet](FEATURES.md#planned--not-done-yet) checklist for the current list of unfinished features.

[Back to README](../README.md)
