import math
import csv
import numpy as np
import joblib               #save model in joblib format (fromsklearn)
import os

from sklearn.model_selection import train_test_split                  #split data to train model
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix     #for model performance output
from sklearn.ensemble import RandomForestClassifier                   #random forest classifier making decision trees to vote on letter
from sklearn.svm import SVC                                           #support vector classifier draws smooth curved geometric boundaries between different hand shapes
from sklearn.neural_network import MLPClassifier                      #a neural network classifier with layers of connecton neurons
from sklearn.neighbors import KNeighborsClassifier                    #k nearest neighbours

#libs to make gui
import platform
import tkinter as tk
from tkinter import messagebox

base_dir = os.path.dirname(os.path.abspath(__file__))              # project root
data_dir = os.path.join(base_dir, "data")                          # data/ folder
models_dir = os.path.join(base_dir, "models")                      # models/ folder
os.makedirs(models_dir, exist_ok=True)                             # create it if missing
csv_file = os.path.join(data_dir, "asl_data.csv")
model_file = os.path.join(models_dir, "asl_model.joblib")

#function to mirror features for opposite hand (left to right & right to left)
def mirror_features(row_42):
    return [-val if i % 2 == 0 else val for i,val in enumerate(row_42)] #flips every x-coordinate (even index) to its negative; keeps y-coordinates (odd index) the same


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

def mirror_and_upgrade(X_raw,y_raw):
    X_upgraded=[]
    y_upgraded=[]

    for raw_42,label in zip(X_raw,y_raw):

        X_upgraded.append(upgrade_features(raw_42))
        y_upgraded.append(label)        #original hand upgraded features

        mirrored_42 = mirror_features(raw_42)
        X_upgraded.append(upgrade_features(mirrored_42))        #flipped hand upgraded features
        y_upgraded.append(label)

    return np.array(X_upgraded),np.array(y_upgraded)




# if not os.path.exists(csv_file):
#     print("Error: 'asl_data.csv' not found! Collect Data first.")
#     exit()

# X = []    #measurements (input)
# y = []    #represented symbol (output)

# #reading collected data and storing features
# with open(csv_file, mode= "r") as f:
#    reader = csv.reader(f)
#    for row in reader:
#       if len(row) == 43:        #1 symbol and 42 measurements
#          y.append(row[0])       #add symbol to y
#          raw_measurements = [float(value) for value in row[1:]]       #converting string to float must and [1:] slices first index 0 so no symbols
#          X.append(upgrade_features(raw_measurements))       #adding all measurements and upgraded features to X

# #converts python lists into fast 2D NumPy arrays (matrices) required by scikit-learn for matrix math and .shape
# X = np.array(X)
# y = np.array(y)

# #prompt if not enough letters to classify
# if len(set(y)) < 2:
#     print(f"Need at least 2 different letters to train! Currently found: {set(y)}")
#     exit()

# print(f"Total samples loaded: {len(y)} | Classes found ({len(set(y))}): {sorted(list(set(y)))}")
# print(f"Features per sample: {X.shape[1]}\n")

# #train test split on data: 20% test and 80% train, random state randomizes sample
# #stratify=y ensures every letter in y is split 80/20 evenly so no letter is underrepresented in training or testing
# X_train , X_test, y_train, y_test = train_test_split( X,y, train_size=0.2, random_state=1 , stratify=y)

# #dictionary of 4 classifiers
# model = {
#   "Random Forest": RandomForestClassifier(n_estimators=200,random_state=1),
#   #random forest with 200 decision trees
#   "Support Vector Machine (SVM)": SVC(kernel="rbf", C=10,probability=True,random_state=1),
#   #SVM using rbf kernel (radial basis function) to draw smooth curve boundaries instead of flat lines, C controls how strict boundary is and 1 is most relaxed 10 is most strict, probability helps show confidence later on
#   "Multilayer Perceptron (MLP) Neural Network": MLPClassifier(hidden_layer_sizes=(128,64), max_iter=1000, random_state=1),
#   #2 layers is good, more overkill and first layer should be roughly equal or larger than features and preferably in powers of 2 (123 so 128 size) and next layer should be half of previous
#   #max_iter sets max passes or epochs before processing stops, its just a cap
#   "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=7, weights="distance")
#   #using KNN with comparison of 7 neighbours and weighting by distance from neighbours
# }

# #initializing winner tracker variables
# best_model = None
# best_name = ""
# best_accuracy = -1.0
# best_prediction = None

# #training and comparing models
# print("TRAINING AND COMPARING CLASSIFIERS")
# for names,classifier_model in model.items():
#   classifier_model.fit(X_train,y_train)
#   y_prediction = classifier_model.predict(X_test)
#   accuracy = accuracy_score(y_test,y_prediction)
#   print(f"{names} : accuracy={accuracy}")

#   if accuracy > best_accuracy:
#     best_accuracy = accuracy
#     best_model = classifier_model
#     best_name = names
#     best_pred = y_prediction

# #winner model report
# print(f"Winner Model = {best_name} and Accuracy = {best_accuracy}")
# print("DETAILED PER-LETTER REPORT (FOR WINNING MODEL)")
# print(classification_report(y_test, best_pred))

# #save best model
# joblib.dump({"model": best_model, "name": best_name}, model_file)
# print(f"Saved winning model '{best_name}' to '{model_file}'")

#MAKING GUIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII

#helper function to print text inside the tkinter report box instead of terminal
def log_message(text):
    output_box.config(state=tk.NORMAL)      #unlocks the text box temporarily so python can write into it
    output_box.insert(tk.END, text + "\n")  #inserts the new text line at the bottom (END) of the box
    output_box.see(tk.END)                  #autoscrolls to the bottom as new lines appear
    output_box.config(state=tk.DISABLED)    #locks the text box again so the user cannot accidentally type inside the report
    root.update()                           #refreshes the window immediately so each model's result appears live one by one

#helper function to format a confusion matrix as aligned plain text for the report box
def format_confusion_matrix(cm, labels):
    labels = [str(label) for label in labels]
    column_width = max(6, max(len(label) for label in labels) + 1)
    header = " " * column_width + "".join(f"{label:>{column_width}}" for label in labels)
    lines = [header]
    for label, row in zip(labels, cm):
        lines.append(f"{label:>{column_width}}" + "".join(f"{int(value):>{column_width}}" for value in row))
    return "\n".join(lines)

#function that runs when you click the Train button or press Enter
def run_training():
    #clear any old results from the text box before starting a new training run
    output_box.config(state=tk.NORMAL)
    output_box.delete("1.0", tk.END)        #"1.0" means line 1, character 0 (deletes everything in the box)
    output_box.config(state=tk.DISABLED)

    if not os.path.exists(csv_file):
        #oldcode -  print("Error: 'asl_data.csv' not found! Collect Data first.")
        #oldcode -  exit()
        messagebox.showerror("Error", "'asl_data.csv' not found! Collect Data first.")
        return

    status_label.config(text="Loading dataset and upgrading features...", fg="#f0ad4e")
    root.update()

    X = []    #measurements (input)
    y = []    #represented symbol (output)

    #reading collected data and storing features
    with open(csv_file, mode="r") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) == 43:        #1 symbol and 42 measurements
                y.append(row[0])       #add symbol to y
                raw_measurements = [float(value) for value in row[1:]]       #converting string to float must and [1:] slices first index 0 so no symbols
                X.append(raw_measurements)       #adding all measurements to X

    #converts python lists into fast 2D NumPy arrays (matrices) required by scikit-learn for matrix math and .shape
    X = np.array(X)
    y = np.array(y)

    #prompt if not enough letters to classify
    if len(set(y)) < 2:
        #oldcode -  print(f"Need at least 2 different letters to train! Currently found: {set(y)}")
        #oldcode -  exit()
        messagebox.showwarning("Warning", f"Need at least 2 different letters to train! Currently found: {set(y)}")
        status_label.config(text="Training Cancelled: Need at least 2 letters", fg="#ff5555")
        return

    log_message(f"Total raw samples loaded: {len(y)}\nClasses found ({len(set(y))}): {sorted(list(set(y.tolist())))}\n")

    #train test split on data: 20% test and 80% train, random state randomizes sample
    #stratify=y ensures every letter in y is split 80/20 evenly so no letter is underrepresented in training or testing
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)

    #mirror and upgrade training set (doubles training samples: 80% x 2 = 160% data)
    X_train, y_train = mirror_and_upgrade(X_train_raw, y_train_raw)

    #mirror and upgrade testing set so models are tested on both left and right hands
    X_test, y_test = mirror_and_upgrade(X_test_raw, y_test_raw)


    log_message(f"After Left/Right Hand Mirroring:")
    log_message(f"• Training samples: {len(y_train)} (80% original + 80% mirrored opposite hand)")
    log_message(f"• Testing samples:  {len(y_test)} (20% original + 20% mirrored opposite hand)")
    log_message(f"• Features per sample: {X_train.shape[1]}\n")


    #ADDING NOISE TO TEST VALUES TO BETTER ACCOUNT FOR JITTER
    rng = np.random.RandomState(1)                              #creates a locked random number generator using seed 1
    X_test_noisy = X_test + rng.normal(0, 0.02, X_test.shape)   #adds tiny 2% (0.02) random hand-shake jitter to every number in X_test by adding tiny rands in range of 0.02 around 0 and adding them to X_test

    #dictionary of 4 classifiers
    model = {
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=1),
        #random forest with 200 decision trees
        "Support Vector Machine (SVM)": SVC(kernel="rbf", C=10, probability=True, random_state=1),
        #SVM using rbf kernel (radial basis function) to draw smooth curve boundaries instead of flat lines, C controls how strict boundary is and 1 is most relaxed 10 is most strict, probability helps show confidence later on
        "Multilayer Perceptron (MLP) Neural Network": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000, random_state=1),
        #2 layers is good, more overkill and first layer should be roughly equal or larger than features and preferably in powers of 2 (123 so 128 size) and next layer should be half of previous
        #max_iter sets max passes or epochs before processing stops, its just a cap
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=5, weights="distance")
        #using KNN with comparison of 5 neighbours and weighting by distance from neighbours
    }

    #initializing winner tracker variables
    best_model = None
    best_name = ""
    best_accuracy = -1.0
    best_confidence = -1.0
    best_prediction = None

    #training and comparing models
    log_message("TRAINING AND COMPARING CLASSIFIERS...")
    for names, classifier_model in model.items():
        status_label.config(text=f"Training {names}...", fg="#f0ad4e")
        root.update()

        classifier_model.fit(X_train, y_train)
        y_prediction = classifier_model.predict(X_test_noisy)
        accuracy = accuracy_score(y_test, y_prediction)

        probabilities = classifier_model.predict_proba(X_test_noisy)                #gets probability (0.0 to 1.0) for every letter on every test sample
        confidence = np.mean(np.max(probabilities, axis=1))                         #takes the winning letter's probability for each sample and averages them

        log_message(f"{names:<45} : accuracy = {accuracy * 100:.2f}%  ({accuracy:.4f})  |  confidence = {confidence * 100:.2f}%")

        #28x28 confusion matrix: rows are the true signs and columns are the predicted signs
        cm = confusion_matrix(y_test, y_prediction, labels=classifier_model.classes_)
        log_message(f"\nConfusion Matrix - {names} (rows = true, columns = predicted):\n{format_confusion_matrix(cm, classifier_model.classes_)}")



        if (accuracy, confidence) > (best_accuracy, best_confidence):
            best_accuracy = accuracy
            best_model = classifier_model
            best_name = names
            best_confidence = confidence
            best_prediction = y_prediction

    #winner model report
    log_message(f"\nWinner Model = {best_name}  |  Accuracy = {best_accuracy * 100:.2f}%    |  confidence = {best_confidence * 100:.2f}%")
    log_message("\nDETAILED PER-LETTER REPORT (FOR WINNING MODEL)")
    log_message(classification_report(y_test, best_prediction))

    #save best model
    joblib.dump({"model": best_model, "name": best_name}, model_file)
    log_message(f"Saved winning model ('{best_name}') to '{model_file}'!")

    status_label.config(text=f"Winner: {best_name} ({best_accuracy * 100:.2f}%)  ➔  Saved to asl_model.joblib!", fg="#00ff00")

#function to identify and get the count of all the samples (get a summary)
def get_all_counts_text():
    if not os.path.exists(csv_file):                    #checks and returns none if csv file not exists
        return "Saved Samples: None yet"                
    counts = {}                                         #empty dictionary to store {letter: sample_count}
    with open(csv_file, mode="r", newline="") as f:     #opens csv file in read mode
        for row in csv.reader(f):                       #loops through every row in the csv
            if row:                                     #ignores any empty rows
                lbl = row[0]                            #first column (index 0) is the letter name
                counts[lbl] = counts.get(lbl, 0) + 1    #increments the count for that letter

    if not counts:                                      #if dictionary empty return none
        return "Saved Samples: None yet"                 
    summary = "  |  ".join(f"{keylabel}: {counts[keylabel]}" for keylabel in sorted(counts))
    return f"Dataset Summary  ➔  {summary}"


#making a window
root = tk.Tk()                                          #root is our window
root.title("Model Training & Comparison")               #title of window
root.configure(bg="#1e1e2e")                            #window background color
root.geometry("1280x720")

#opening window as maximized
if platform.system() == "Linux":
    root.attributes("-zoomed", True)
else:
    root.state("zoomed")                                #works on windows


#top status banner showing current training progress or winning model
status_label = tk.Label(root, text="Ready to Train Classifiers (Press [Enter] or Click Train)", font=("Arial", 18, "bold"), bg="#11111b", fg="#00ff00", pady=10)
status_label.pack(side=tk.TOP, fill=tk.X)               #docks banner at top and stretches across full width (X-axis)


#bottom summary banner showing sample counts in asl_data.csv
summary_label = tk.Label(root, text=get_all_counts_text(), font=("Arial", 12, "bold"), bg="#11111b", fg="#00e5ff", pady=10, padx=15, justify="center", wraplength=1200)
summary_label.pack(side=tk.BOTTOM, fill=tk.X)           #docks banner at bottom and stretches across full width (X-axis)


#middle container holding the report box on the left and button panel on the right
main_frame = tk.Frame(root, bg="#1e1e2e", padx=15, pady=10)
main_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)


#right sidebar frame for buttons
control_frame = tk.Frame(main_frame, bg="#2a2a3c", padx=25, pady=20)
control_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(15, 0))

#left container for the training report output box
report_container = tk.Frame(main_frame, bg="#11111b")
report_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

#multi-line text box to display accuracy scores, confusion matrices and classification_report table
output_box = tk.Text(report_container, font=("Consolas", 13), bg="#11111b", fg="#ffffff", padx=20, pady=20, state=tk.DISABLED, wrap=tk.NONE)
output_y_scroll = tk.Scrollbar(report_container, orient=tk.VERTICAL, command=output_box.yview)
output_x_scroll = tk.Scrollbar(report_container, orient=tk.HORIZONTAL, command=output_box.xview)
output_box.configure(yscrollcommand=output_y_scroll.set, xscrollcommand=output_x_scroll.set)
output_box.grid(row=0, column=0, sticky="nsew")
output_y_scroll.grid(row=0, column=1, sticky="ns")
output_x_scroll.grid(row=1, column=0, sticky="ew")
report_container.grid_rowconfigure(0, weight=1)
report_container.grid_columnconfigure(0, weight=1)

tk.Label(control_frame, text="Training Controls", font=("Arial", 16, "bold"), bg="#2a2a3c", fg="white").pack(pady=10)

#green button starts training and saves the winning model
train_btn = tk.Button(control_frame, text="Train Models [Enter]", font=("Arial", 14, "bold"), bg="#5cb85c", fg="white", width=22, command=run_training)
train_btn.pack(pady=10, ipady=6)

#dark grey button closes the window
quit_btn = tk.Button(control_frame, text="Quit [Esc]", font=("Arial", 14, "bold"), bg="#44445c", fg="white", width=22, command=root.destroy)
quit_btn.pack(side=tk.BOTTOM, pady=10, ipady=6)


#handles keyboard shortcuts (Enter to train, Esc to quit)
def on_key_press(event):
    if event.keysym in ("Return", "KP_Enter"):          #if Enter key is pressed, start training
        run_training()
    elif event.keysym == "Escape":                      #if Escape key is pressed, close window
        root.destroy()


root.bind("<KeyPress>", on_key_press)                   #binds keyboard keys to on_key_press
log_message("Click 'Train Models [Enter]' to train and compare Random Forest, SVM, MLP Neural Network, and KNN...")
root.mainloop()                                         #starts the tkinter GUI loop

