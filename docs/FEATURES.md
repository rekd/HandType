# Feature Checklist

## Working Now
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

## Planned / Not Done Yet
- [ ] Collect data and train models directly from the main app
- [ ] Move camera index, unified theme, and file paths into a config file instead of hard-coding them
- [ ] Support punctuation signs alongside letters and words
- [ ] Add an in-app visual reference legend showing hand shapes for all supported signs
- [ ] Add Text-to-Speech
- [ ] Accept a prediction only if the hand is close enough to that sign's training samples
