# Application of ICT: CS117

## Project Proposal

![NUST Logo](assets/nust_logo_blue.png)

### Sign Recognition System: Real-Time ASL-to-Text with Virtual Keyboard Output

| Field | Detail |
| :--- | :--- |
| Submitted to | Dr Sadiq Amin |
| Department | School of Electrical Engineering and Computer Science (SEECS), NUST |
| Course | Application of ICT (CS117) |
| Date | December 2026 |

### Group Members

| Name | CMS ID |
| :--- | :--- |
| Muhammad Hamza | 603156 |
| Aayan Amir Mughal | 593458 |
| Muhammad Musab | 590541 |
| Usman Awais | 587500 |

---

## 1. Introduction

Sign language is the main mode of communication for people with hearing and speech
impairments. Most people outside this community do not understand it, which creates a
communication gap in everyday situations such as conversations, classrooms and online
chat. This project proposes a desktop application that will read hand signs from a
webcam, convert them into text, compile that text into words and sentences, and type
the result directly into any open application on the computer.

The proposed system will use hand landmark coordinates instead of full camera images.
This keeps the input small, reduces the effect of background and lighting, and allows
real-time prediction on an ordinary laptop.

## 2. Problem Statement

Common sign recognition prototypes treat the problem as image classification. Raw
images contain far more information than needed, so such systems are usually slow,
sensitive to background changes, and unstable when the hand moves. In addition, many
prototypes stop at showing a predicted letter on screen and do not provide a practical
way to use the output in another application.

This project will address both issues by (a) using the 21 geometric hand landmarks
produced by MediaPipe as the input, and (b) providing a complete pipeline from data
collection to model training to a real-time translator with keyboard output.

## 3. Objectives

- To develop a webcam-based tool for collecting labelled hand-sign samples.
- To convert 21 hand landmarks into 42 wrist-relative, scale-invariant coordinates.
- To expand those 42 values into 123 geometric features describing finger distances and curls.
- To train and compare Random Forest, SVM, MLP Neural Network and K-Nearest Neighbours, then select the best performing classifier.
- To build graphical interfaces for collecting data, training models and running the translator.
- To implement live prediction with smoothing, sentence building and OS-level virtual keyboard output.
- To evaluate the system using accuracy, confidence and per-sign classification reports.

## 4. Proposed Methodology

**Phase 1: Requirement analysis and literature review.**  
The required hardware and software will be identified, and existing hand landmark and
classification approaches will be reviewed.

**Phase 2: Dataset creation.**  
A Tkinter GUI tool will be developed to display the live camera feed and record samples.
Each recorded sample will store the 21 landmarks of one hand, normalised relative to the
wrist into 42 numbers, together with its label. The tool will support saving, undoing
and deleting samples, plus continuous auto-record. Samples will be collected for the
required letters and words.

**Phase 3: Feature engineering.**  
Each 42-value row will be expanded to 123 features. These will include distances from
the thumb tip to other joints, distances between adjacent fingertips, and distances from
each fingertip to its base knuckle. These measurements describe hand shape while
remaining independent of hand size and distance from the camera.

**Phase 4: Model training and comparison.**  
The dataset will be split into training and testing sets. Four classifiers, namely
Random Forest, SVM, MLP Neural Network and K-Nearest Neighbours, will be trained and
compared. Small Gaussian jitter will be added to the test data to simulate natural hand
shake. Accuracy, average confidence and a per-sign classification report will be used
to choose the winning model, which will be saved for later use.

**Phase 5: Application development.**  
Three dark-themed Tkinter interfaces will be developed: the data collector, the model
training dashboard, and the real-time translator. The translator will load the trained
model, predict the sign from each camera frame, and smooth predictions over a rolling
window of ten frames to avoid flickering. A live confidence value will be displayed.

**Phase 6: Virtual keyboard output.**  
Controls for adding a sign, adding a space, backspace and clear will allow the user to
compile a sentence. A typing module will then use `pyautogui` to type the compiled text
into another application after a short countdown that gives the user time to focus the
target window.

**Phase 7: Testing and evaluation.**  
The complete pipeline will be tested with different users, hand distances and lighting
conditions. Accuracy, confidence and response time will be recorded.

## 5. Tools and Technologies

| Area | Tools |
| :--- | :--- |
| Language | Python 3.12 |
| Computer vision | OpenCV, MediaPipe, cvzone |
| Machine learning | scikit-learn (Random Forest, SVM, MLP, KNN), joblib |
| GUI | Tkinter, Pillow |
| Data handling | NumPy, pandas, CSV |
| Keyboard output | pyautogui |
| Platform | Windows or Linux with a webcam |

## 6. Expected Deliverables

- Source code for the collection, training and translation modules.
- A labelled dataset of hand landmark samples.
- A trained classifier file and the comparison report.
- A working real-time translator with keyboard output.
- This proposal and a final project report.

## 7. Expected Limitations

- The system will track one hand at a time.
- Accuracy will depend on the number and quality of collected samples.
- Performance may drop in poor lighting or cluttered backgrounds.
- The vocabulary will be limited to the signs present in the dataset.

## 8. Conclusion

The proposed system will combine hand landmark geometry, classifier comparison and a
practical desktop interface into a complete ASL-to-text application. By typing the
compiled text directly into external applications, it is expected to provide a useful
and low-cost assistive tool for communication.
