# Project Files by Role

## Main Program
| File | Purpose |
| :--- | :--- |
| `run_main.py` | Final real-time translator GUI app with sentence building, autocomplete, keyboard output, and live typing (<kbd>L</kbd>) — the main program you run |

## Data Collection
| File | Purpose |
| :--- | :--- |
| `data_collection.py` | GUI webcam tool that records normalized landmark samples into `data/asl_data.csv` |
| `data/asl_data.csv` | Collected landmark dataset (9,175 samples, 28 classes) |
| `legacy/data_collection_cmd.py` | Original command-line collector that `data_collection.py` evolved from |

## Model Training
| File | Purpose |
| :--- | :--- |
| `train_model.py` | GUI trainer that compares 4 classifiers, mirrors samples for both hands, and saves the winner to `models/asl_model.joblib` |
| `models/asl_model.joblib` | Winning trained classifier (currently K-Nearest Neighbours with 7 distance-weighted neighbours, 28 classes), loaded by `run_main.py` |
| `models/legacy_asl_model.pkl` | Earlier pickle-format Random Forest model kept for reference |
| `legacy/train_multiple.py` | Intermediate terminal-based 4-model comparison script |
| `legacy/train_randomforest(usingpickle).py` | Original Random Forest trainer producing `models/legacy_asl_model.pkl` |

## Testing & Experiments
| File | Purpose |
| :--- | :--- |
| `legacy/test_model_joblib.py` | Intermediate webcam tester that led to `run_main.py` |
| `legacy/test_randomforest(usingpickle).py` | Earliest webcam tester built for the original pickle model |

## Assets & Setup
| File | Purpose |
| :--- | :--- |
| `data/words.txt` | 9,966 common English words used for autocomplete |
| `docs/assets/` | Diagrams, GUI screenshots, and the sign legend chart |
| `docs/FEATURES.md` | Full feature checklist, including planned work |
| `docs/SIGN_LEGEND.md` | Sign chart and instructions for all 28 classes |
| `docs/ROADMAP.md` | Project history and evolution |
| `word_data.py` | Helper that downloads and formats `data/words.txt` |
| `hand_landmarker.task` | Unused MediaPipe hand landmark asset, kept for reference |
| `requirements.txt` | Python package list for environment setup |
| `.gitignore` | Excludes `.venv/`, `__pycache__/`, and temporary files from Git |
| `README.md` | Project overview and quick-start documentation |

[Back to README](../README.md)
