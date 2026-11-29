import math
import csv
import numpy as np
import joblib               #save model in joblib format (fromsklearn)
import os

from sklearn.model_selection import train_test_split                  #split data to train model
from sklearn.metrics import accuracy_score, classification_report     #for model performance output
from sklearn.ensemble import RandomForestClassifier                   #random forest classifier making decision trees to vote on letter
from sklearn.svm import SVC                                           #support vector classifier draws smooth curved geometric boundaries between different hand shapes
from sklearn.neural_network import MLPClassifier                      #a neural network classifier with layers of connecton neurons
from sklearn.neighbors import KNeighborsClassifier                    #k nearest neighbours

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project root (this script lives in legacy/)
data_dir = os.path.join(base_dir, "data")                          # data/ folder
models_dir = os.path.join(base_dir, "models")                      # models/ folder
os.makedirs(models_dir, exist_ok=True)                             # create it if missing
csv_file = os.path.join(data_dir, "asl_data.csv")
model_file = os.path.join(models_dir, "asl_model.joblib")

#function to increase the features of each sample by using more parameters that help model better distinguish our data f
def upgrade_features(row_42):
    

    points=[(row_42[i],row_42[i+1]) for i in range (0,42,2)]            #count by step of 2 and save x,y in points of eachs sample
    extra_features = list(row_42)                                     #turns existing row into a list to add features to later on


    #code to measure point distances relative to thumb tip
    thumb_x,thumb_y = points[4]                                       #4 is index of thumb tip and we will take measurements relative to it
    for i in range(2,21):
        if i != 4:                                                    
          #skips point 4 because measuring distance from thumb tip to itself is 0
          x_distance, y_distance = points[i][0] - thumb_x, points[i][1] - thumb_y   #gets x and y distance from thumb tip for each point
          euclidean_distance = math.hypot(x_distance,y_distance)      #gets hypotenuse or eucalidean distance
          extra_features.extend([x_distance,y_distance,euclidean_distance])     #add this list to the features list

    #code to measure finger tips distances
    for tip1 in range(4,20,4):                                           #indexes of tips come at a distance of 4
      tip2 = tip1 + 4                                                    #indexes of tips come at a distance of 4 (stops at 16 so tip2 stops at 20)
      x_distance,y_distance = points[tip1][0] - points[tip2][0] ,  points[tip1][1] - points[tip2][1]    #difference of x distances and y distances of two finger tips
      euclidean_distance = math.hypot(x_distance,y_distance)      #gets hypotenuse or eucalidean distance
      extra_features.extend([x_distance,y_distance,euclidean_distance])

    #code to measure finger curl length (fingertip to its own base knuckle)
    for tip in range(4,21,4):                                       #all 5 fingertips: 4, 8, 12, 16, 20
      base = tip - 3                                               #base knuckle of that same finger is 3 indexes before its tip (1, 5, 9, 13, 17)
      x_distance,y_distance = points[tip][0] - points[base][0] , points[tip][1] - points[base][1]
      euclidean_distance = math.hypot(x_distance,y_distance)
      extra_features.extend([x_distance,y_distance,euclidean_distance])

    return extra_features     #now we have 123 features

if not os.path.exists(csv_file):
    print("Error: 'asl_data.csv' not found! Collect Data first.")
    exit()

X = []    #measurements (input)
y = []    #represented symbol (output)

#reading collected data and storing features
with open(csv_file, mode= "r") as f:
   reader = csv.reader(f)
   for row in reader:
      if len(row) == 43:        #1 symbol and 42 measurements
         y.append(row[0])       #add symbol to y
         raw_measurements = [float(value) for value in row[1:]]       #converting string to float must and [1:] slices first index 0 so no symbols
         X.append(upgrade_features(raw_measurements))       #adding all measurements and upgraded features to X

#converts python lists into fast 2D NumPy arrays (matrices) required by scikit-learn for matrix math and .shape
X = np.array(X)
y = np.array(y)

#prompt if not enough letters to classify
if len(set(y)) < 2:
    print(f"Need at least 2 different letters to train! Currently found: {set(y)}")
    exit()

print(f"Total samples loaded: {len(y)} | Classes found ({len(set(y))}): {sorted(list(set(y)))}")
print(f"Features per sample: {X.shape[1]}\n")