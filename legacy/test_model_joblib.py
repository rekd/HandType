import math
import os
import cv2
from cvzone.HandTrackingModule import HandDetector
import joblib

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project root (this script lives in legacy/)
model = joblib.load(os.path.join(base_dir, "models", "asl_model.joblib"))

# Single-core is faster for 1-row real-time webcam frames
model.n_jobs = 1

CONFIDENCE_THRESHOLD = 0.50  # Adjust between 0.50 and 0.75 as needed

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
detector = HandDetector(maxHands=1)

word_string = ""
current_letter = ""


def normalize_landmarks(points):
  base_x = points[0][0]
  base_y = points[0][1]
  row = []
  for px, py, pz in points:
    row.extend([px - base_x, py - base_y])
  max_val = max(map(abs, row)) or 1
  row_42 = [round(val / max_val, 4) for val in row]

  # --- UPGRADED FINGER-TO-FINGER FEATURES ---
  pts = [(row_42[i], row_42[i + 1]) for i in range(0, 42, 2)]
  extra = list(row_42)

  # 1. Thumb Tip (4) to other joints
  tx, ty = pts[4]
  joint_indices = (2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20)
  for i in joint_indices:
    dx = pts[i][0] - tx
    dy = pts[i][1] - ty
    extra.extend([dx, dy, math.hypot(dx, dy)])

  # 2. Adjacent Fingertips (U vs V vs R)
  tip_pairs = ((8, 12), (12, 16), (16, 20), (4, 8), (4, 12), (4, 20))
  for a, b in tip_pairs:
    dx = pts[a][0] - pts[b][0]
    dy = pts[a][1] - pts[b][1]
    extra.extend([dx, dy, math.hypot(dx, dy)])

  # 3. Finger Curl (Tip to base knuckle)
  curl_pairs = ((8, 5), (12, 9), (16, 13), (20, 17))
  for tip, base in curl_pairs:
    dx = pts[tip][0] - pts[base][0]
    dy = pts[tip][1] - pts[base][1]
    extra.append(math.hypot(dx, dy))

  return extra


# Mouse click handler for the on-screen CAPTURE button
def mouse_click(event, x, y, flags, param):
  global word_string, current_letter
  if event == cv2.EVENT_LBUTTONDOWN:
    # Check if click is inside the Capture button box: x(20 to 170), y(80 to 130)
    if 20 <= x <= 170 and 80 <= y <= 130 and current_letter:
      word_string += current_letter


cv2.namedWindow("ASL Recognizer")
cv2.setMouseCallback("ASL Recognizer", mouse_click)

while True:
  success, img = cap.read()
  if not success:
    break
  hands, img = detector.findHands(img, draw=True)
  current_letter = ""

  if hands:
    points = hands[0]["lmList"]

    # Predict probabilities across all letters
    features = normalize_landmarks(points)
    probs = model.predict_proba([features])[0]
    max_idx = probs.argmax()
    confidence = probs[max_idx]

    x, y, w, h = hands[0]["bbox"]

    if confidence >= CONFIDENCE_THRESHOLD:
      current_letter = model.classes_[max_idx]
      label = f"{current_letter} ({int(confidence * 100)}%)"
      color = (0, 255, 0)  # Green
    else:
      current_letter = ""
      label = "Unidentified"
      color = (0, 0, 255)  # Red

    cv2.putText(
        img, label, (x, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3
    )

  # --- UI OVERLAY ---
  # 1. Word String Banner at the top
  cv2.rectangle(img, (0, 0), (img.shape[1], 60), (40, 40, 40), cv2.FILLED)
  cv2.putText(
      img,
      f"Word: {word_string}",
      (20, 40),
      cv2.FONT_HERSHEY_SIMPLEX,
      1,
      (255, 255, 255),
      2,
  )

  # 2. On-Screen "CAPTURE" Button
  cv2.rectangle(img, (20, 80), (170, 130), (0, 180, 0), cv2.FILLED)
  cv2.putText(
      img,
      "CAPTURE (C)",
      (30, 112),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.6,
      (255, 255, 255),
      2,
  )

  cv2.imshow("ASL Recognizer", img)

  key = cv2.waitKey(1)
  if key == 27:  # Esc quits
    break
  elif key == ord("c") and current_letter:  # 'C' appends current letter
    word_string += current_letter
  elif key == 32:  # Spacebar adds space
    word_string += " "
  elif key == 8:  # Backspace deletes last character
    word_string = word_string[:-1]

cap.release()
cv2.destroyAllWindows()
