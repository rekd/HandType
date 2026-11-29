import cv2
from cvzone.HandTrackingModule import HandDetector
import csv
import os
import platform

#prompt for data collection for a specific letter or word (string)
LETTER = input("Enter the letter to collect data for (CASE SENSITIVE, e.g., A, B): ").strip()       #stripping to remove any leading or trailing whitespace from the input which might cause errors

if platform.system() == "Windows":              #for windows we are using CAP_DSHOW to use windows camera driver instead of default as it is faster and more reliable for windows
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)     #selecting camera id 0
else:
    cap = cv2.VideoCapture(0)                   #for linux as linux doesn't have CAP_DSHOW we are using default camera driver

#cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)       
detector = HandDetector(maxHands=1)             #only 1 hand used
savecounter = 0                                 #counter for number of samples saved


#path to the sample csv file
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project root (this script lives in legacy/)
data_dir = os.path.join(base_dir, "data")                   #data/ folder
os.makedirs(data_dir, exist_ok=True)                       #create the folder if it is missing
csv_file = os.path.join(data_dir, "asl_data.csv")     


#pairs of the 21 points joined by a bone in mediapipe hand skeleton for reference
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (9, 10), (10, 11), (11, 12), (13, 14), (14, 15), (15, 16),
         (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17), (0, 17)]

#normalizes the 21 landmark coordinates of the hand skeleton points to be relative to the wrist (point 0 as reference) and scales them between -1 and 1
def normalize_landmarks(points):
    #makes coordinates relative to the wrist (point 0) and scales them between -1 and 1, -x for left and -y for up, +x for right and +y for down, z is ignored as we are only using 2D coordinates
    base_x, base_y = points[0][0], points[0][1]         #base wrist points from which all coordinates will be made relative to, points[0] is the wrist point and points[0][0] is the x coordinate and points[0][1] is the y coordinate
    row = []

    #subtracting the wrist coordinates shifts the origin (0, 0) directly to the wrist
    for px, py, pz in points:           #pz not used as we are only using 2D coordinates for the hand skeleton points
        row.extend([px - base_x, py - base_y])       #.extend extends list to next indexes and we do this to make the coordinates relative to the wrist (point 0) 

    #scale invariance (so hand distance from camera doesn't matter)
    max_val = max(map(abs, row)) or 1               #map applies absolute to whole row so values postive then max chooses max value from rows
    #checks for maximuum value in the row and if max_val is 0 then it will be set to 1 to avoid division by zero error
    return [round(val / max_val, 4) for val in row]     #dividing by the largest absolute coordinate value forces all points into the [-1.0, 1.0] range

while True:
    success, img = cap.read()   #read the camera frame
    if not success:
        break                   #if camera frame cant be read we will break out of loop
    hands, img = detector.findHands(img, draw=False)        #draw=False means we are not drawing the pink box and green dots on the hand as we will draw our own skeleton instead

    if hands:
        points = hands[0]['lmList']     #we are only using 1 hand so we take the first hand detected and get its landmark points

        # Draw your custom skeleton
        for a, b in BONES:
            cv2.line(img, tuple(points[a][:2]), tuple(points[b][:2]), (255, 255, 255), 3)   #this draws the bones of the hand skeleton in white color with thickness of 3 and and b are the indices of the two points to be connected by a line and points[a][:2] gives the x and y coordinates of point a and points[b][:2] gives the x and y coordinates of point b
        for px, py, pz in points:
            cv2.circle(img, (px, py), 5, (0, 0, 255), cv2.FILLED)                           #this draws the landmark points of the hand skeleton in red color with radius of 5 and px, py are the x and y coordinates of the landmark point and pz is the depth coordinate which we are not using here as pnly frames

    #display status on screen
    cv2.putText(img, f"Letter: '{LETTER}' | Saved: {savecounter} (Hold 'S' to save)",   #put a string showing status of data collection on the camera screen
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Data Collection", img)          #show image in a window called data collection

    key = cv2.waitKey(1)            #waitkey is used to capture the key pressed by the user and 1 means we are waiting for 1 millisecond for a key press
    if key == 27:  #key is 27 as it is esc and esc quits our program otherwise it loops forever
         break
    if (key & 0xFF) in (ord("s"), ord("S")) and hands:      #ord returns ascii for letter
        #normalize the 21 points into 42 numbers and save to CSV
        features = normalize_landmarks(points)
        with open(csv_file, mode="a", newline="") as f:         #appends the new data (features list) to the existing csv file instead of overwriting it
            writer = csv.writer(f)
            writer.writerow([LETTER] + features)
        savecounter += 1                                        #save counter increment by 1 and prompted
        print(f"Saved {LETTER}: {savecounter}")

cap.release()
cv2.destroyAllWindows()

