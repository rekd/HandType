#pip install pyautogui
import cv2
from cvzone.HandTrackingModule import HandDetector      #libs for computervision
import os                                               #let python access OS
import platform                                         #lib to get the type of OS
import math                                             #for math.hypot in upgrade_features
import numpy as np                                      #converts 123 features into 2D array for model prediction
import joblib                                           #loads our saved asl_model.joblib file
import pyautogui                                        #types compiled words as real OS keyboard input
from collections import deque, Counter                  #deque stores last 10 frames; Counter finds most common sign in those 10 frames
import tkinter as tk                                    #gui lib
from tkinter import messagebox                          #imports popup dialog boxes for warnings/errors
from PIL import Image, ImageTk                          #imports Pillow library to convert OpenCV images into Tkinter-compatible images
from word_data import pull_words

#path to the saved trained model file
base_dir = os.path.dirname(os.path.abspath(__file__))              #project root
model_file = os.path.join(base_dir, "models", "asl_model.joblib")   #models/ folder
words_file = os.path.join(base_dir, "data", "words.txt")             #data/words.txt

if not os.path.exists(model_file):
    print("Error: 'asl_model.joblib' not found! Run train_model.py first.")
    exit()

def load_common_words():
    if not os.path.exists(words_file):                 #pull words from internet if not there
        success = pull_words()
        if not success:                             #if cant pull then gives standard words
            return ["HELLO", "HELP", "HOW", "THANK", "YOU", "PLEASE", "YES", "NO", "OKAY"]
    with open(words_file, "r", encoding="utf-8") as f:
        return [line.strip().upper() for line in f if line.strip()]

COMMON_WORDS = load_common_words()
current_suggestions = []   #will hold the top 3 matching words

#load the winning classifier and its name from asl_model.joblib
model_data = joblib.load(model_file)
model = model_data["model"]                             #the trained classifier object
model_name = model_data.get("name", "Classifier")       #the name of the winning classifier

#camera setup for Windows vs Linux
if platform.system() == "Windows":                      #for windows we are using CAP_DSHOW to use windows camera driver instead of default
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)            #selecting camera id 0
else:
    cap = cv2.VideoCapture(0)                           #for linux as linux doesn't have CAP_DSHOW we are using default camera driver

detector = HandDetector(maxHands=1)                     #only 1 hand used

prediction_history = deque(maxlen=10)                   #stores predictions of last 10 frames to smooth out flickering
current_sign = ""                                       #stores the current smoothed letter/word being shown by the hand
current_confidence = 0.0                                #stores the confidence percentage (0 to 100) of the current sign
typed_text = ""                                         #stores the compiled word/sentence built by the user
typing_countdown = False                                #flag to keep the 3-second countdown message visible on the status bar

#THEME PALLETE
THEME = {
    "base": "#1e1e2e",           #main window background
    "mantle": "#181825",         #suggestions bar & secondary background
    "crust": "#11111b",          #top banner & compiled text bar
    "surface": "#252538",        #control panel / sidebar
    "surface_light": "#313244",  #active button background
    "text": "#cdd6f4",           #main text
    "subtext": "#a6adc8",        #secondary text
    "overlay": "#585b70",        #disabled button text

    #Accent colors for buttons
    "green_bg": "#233d34", "green_fg": "#a6e3a1",   #add button 
    "blue_bg": "#263b52",  "blue_fg": "#89b4fa",    #space button 
    "mauve_bg": "#3f2d4e", "mauve_fg": "#cba6f7",   #backspace 
    "red_bg": "#4d232e",   "red_fg": "#f38ba8",     #clear All 
    "peach_bg": "#4a3328", "peach_fg": "#fab387",   #type to keyboard 
    "cyan_bg": "#264f5c",  "cyan_fg": "#89dceb",    #type live 
    "quit_bg": "#313244",  "quit_fg": "#cdd6f4",    #quit

    #Status accents
    "cyan": "#89dceb",           #compiled text & active suggestions
    "yellow": "#f9e2af",         #waiting for hand
}


#LIVE BUFFER TYPING VARIABLES
is_live_typing = False                                  #flag indicating if real-time live typing mode is currently active
live_after_id = None                                    #pending countdown callback, so it can be cancelled
live_buffer_sign = None                                 #tracks the sign currently being held steadily
live_buffer_count = 0                                   #number of consecutive frames the current sign has been held
LIVE_BUFFER_TARGET = 15                                 #short buffer: 15 frames (~0.5s at 30fps) needed before typing
last_typed_sign = None                                  #debounce lock: prevents repeating the same letter until hand resets


def update_suggestions():
    global current_suggestions

    if typed_text and not typed_text.endswith(" "):
        current_word = typed_text.split()[-1].upper()
    else:
        current_word = ""

    current_suggestions = []
    if current_word:
        for w in COMMON_WORDS:
            if w.startswith(current_word) and w != current_word:
                current_suggestions.append(w)
            if len(current_suggestions) == 3:
                break

    buttons = [sugg_btn1, sugg_btn2, sugg_btn3]
    for i in range(3):
        if i < len(current_suggestions):
            buttons[i].config(
                text=f"[{i+1}]  {current_suggestions[i]}",
                state=tk.NORMAL,
                bg=THEME["surface_light"],
                fg=THEME["cyan"]
            )
        else:
            # no word for this slot, disable the button
            buttons[i].config(
                text=f"[{i+1}]  ---",
                state=tk.DISABLED,
                bg=THEME["mantle"],
                fg=THEME["overlay"]
            )

def apply_suggestion(index):
    global typed_text
    if index < len(current_suggestions):
        chosen_word = current_suggestions[index]

        words = typed_text.split()

        if words:
            words[-1] = chosen_word
            typed_text = " ".join(words) + " "
        else:
            typed_text = chosen_word + " "

        sentence_label.config(text=f"Compiled Text  ➔  {typed_text}")
        update_suggestions()

#normalizes the 21 landmark coordinates of the hand skeleton points to be relative to the wrist (point 0 as reference) and scales them between -1 and 1
def normalize_landmarks(points):
    #makes coordinates relative to the wrist (point 0) and scales them between -1 and 1, -x for left and -y for up, +x for right and +y for down, z is ignored as we are only using 2D coordinates
    base_x, base_y = points[0][0], points[0][1]         #base wrist points from which all coordinates will be made relative to
    row = []

    #subtracting the wrist coordinates shifts the origin (0, 0) directly to the wrist
    for px, py, pz in points:                           #pz not used as we are only using 2D coordinates for the hand skeleton points
        row.extend([px - base_x, py - base_y])          #.extend extends list to next indexes to make coordinates relative to wrist (point 0)

    #scale invariance (so hand distance from camera doesn't matter)
    max_val = max(map(abs, row)) or 1                   #map applies absolute to whole row so values positive then max chooses max value
    return [round(val / max_val, 4) for val in row]     #dividing by the largest absolute coordinate value forces all points into [-1.0, 1.0] range

#function to increase the features of each sample by using more parameters that help model better distinguish our data
def upgrade_features(row_42):
    points = [(row_42[i], row_42[i+1]) for i in range(0, 42, 2)]        #count by step of 2 and save x,y in points of each sample
    extra_features = list(row_42)                                       #turns existing row into a list to add features to later on

    #code to measure point distances relative to thumb tip
    thumb_x, thumb_y = points[4]                                        #4 is index of thumb tip and we will take measurements relative to it
    for i in range(2, 21):
        if i != 4:
            #skips point 4 because measuring distance from thumb tip to itself is 0
            x_distance, y_distance = points[i][0] - thumb_x, points[i][1] - thumb_y     #gets x and y distance from thumb tip for each point
            euclidean_distance = math.hypot(x_distance, y_distance)                     #gets hypotenuse or euclidean distance
            extra_features.extend([x_distance, y_distance, euclidean_distance])         #add this list to the features list

    #code to measure finger tips distances
    for tip1 in range(4, 20, 4):                                        #indexes of tips come at a distance of 4 (stops at 16 so tip2 stops at 20)
        tip2 = tip1 + 4                                                 #next adjacent fingertip is 4 indexes ahead
        x_distance, y_distance = points[tip1][0] - points[tip2][0], points[tip1][1] - points[tip2][1]   #difference of x and y distances of two finger tips
        euclidean_distance = math.hypot(x_distance, y_distance)         #gets hypotenuse or euclidean distance
        extra_features.extend([x_distance, y_distance, euclidean_distance])

    #code to measure finger curl length (fingertip to its own base knuckle)
    for tip in range(4, 21, 4):                                         #all 5 fingertips: 4, 8, 12, 16, 20
        base = tip - 3                                                  #base knuckle of that same finger is 3 indexes before its tip (1, 5, 9, 13, 17)
        x_distance, y_distance = points[tip][0] - points[base][0], points[tip][1] - points[base][1]
        euclidean_distance = math.hypot(x_distance, y_distance)
        extra_features.extend([x_distance, y_distance, euclidean_distance])

    return extra_features                                               #now we have 123 features

#function to add the currently detected sign to our compiled word/sentence
def add_current_sign():
    global typed_text
    if current_sign:                                                    #only adds if a hand sign is currently detected on camera
        if len(current_sign) > 1:                                       #if the sign is a whole word like 'Hello' or 'Okay' (more than 1 character)
            if typed_text and not typed_text.endswith(" "):             #if there is already text before it and no space at the end
                typed_text += " "                                       #add a space before the word so it doesn't stick to previous letters
            typed_text += current_sign + " "                            #add the full word plus a space after it
        else:
            typed_text += current_sign                                  #if it's a single letter ('A', 'B'), attach it directly to build a word

        sentence_label.config(text=f"Compiled Text  ➔  {typed_text}")
        update_suggestions()

#function to add a space between words
def add_space():
    global typed_text
    typed_text += " "                                                   #appends a single space to typed_text
    sentence_label.config(text=f"Compiled Text  ➔  {typed_text}")
    update_suggestions()

#function to delete the last character (Backspace)
def backspace_text():
    global typed_text
    typed_text = typed_text[:-1]                                        #[:-1] slices off the very last character of the string
    if typed_text:
        sentence_label.config(text=f"Compiled Text  ➔  {typed_text}")
    else:
        sentence_label.config(text="Compiled Text  ➔  [Empty]")
    update_suggestions()

def shrink_tab(show_video=False):
    if show_video:
        control_frame.pack_forget()     #live mode: keep the camera, hide only the buttons
    else:
        main_frame.pack_forget()        #hides video camera and sidebar buttons
    sentence_label.pack_forget()        #hides sentence bar so only countdown is visible
    suggestion_frame.pack_forget()      #hides word suggestions

    #un-maximize the window
    if platform.system() == "Linux":
        root.attributes("-zoomed", False)
    else:
        root.state("normal")

    #make it a small floating popup at top-left (x=20, y=20)
    root.geometry("400x400+20+20" if show_video else "320x100+20+20")
    root.attributes("-topmost", True)

    #center status_label to fill the entire mini popup
    status_label.pack_forget()
    if show_video:
        status_label.pack(side=tk.TOP, fill=tk.X, before=main_frame)
    else:
        status_label.pack(fill=tk.BOTH, expand=True)
    status_label.config(font=("Arial", 14 if show_video else 20, "bold"), bg=THEME["crust"])

def restore_window():
    root.attributes("-topmost", False)  # disable overlay

    main_frame.pack_forget()            #so everything re-docks in the right order

    #re-dock status bar at top
    status_label.pack_forget()
    status_label.config(font=("Arial", 18, "bold"), pady=10, bg=THEME["crust"])
    status_label.pack(side=tk.TOP, fill=tk.X)

    #re-dock sentence bar at bottom
    sentence_label.config(font=("Arial", 16, "bold"), pady=12, bg=THEME["crust"], fg=THEME["cyan"])
    sentence_label.pack(side=tk.BOTTOM, fill=tk.X)

    #re-dock word suggestion bar directly above sentence bar
    suggestion_frame.pack(side=tk.BOTTOM, fill=tk.X)

    #re-dock main middle container
    main_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
    video_container.pack_forget()
    control_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(15, 0))
    video_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    root.geometry("1280x720")

    #re-maximize window
    if platform.system() == "Linux":
        root.attributes("-zoomed", True)
    else:
        root.state("zoomed")

#function to clear the entire compiled word/sentence
def clear_text():
    global typed_text
    typed_text = ""                                                     #resets string to completely empty
    sentence_label.config(text="Compiled Text  ➔  [Empty]")
    update_suggestions()

#function that waits 5 seconds (so you can click Notepad/Chrome) and then types the compiled word onto the keyboard
def type_to_keyboard():
    global typing_countdown
    if typing_countdown:
        return

    if not typed_text.strip():
        messagebox.showwarning("Warning", "Compile a word or letter first before typing to keyboard!")
        return

    typing_countdown = True
    shrink_tab()
    countdown_step(5)                   # starts live countdown at 5 seconds

def countdown_step(seconds_left):
    if seconds_left > 0:
        # update label with current remaining second
        status_label.config(text=f"Typing in {seconds_left}s...", fg=THEME["cyan"])
        # wait 1000ms (1 second), then run countdown_step with (seconds_left - 1)
        root.after(1000, countdown_step, seconds_left - 1)
    else:
        status_label.config(text="Typing...", fg=THEME["peach_fg"])
        # brief 100ms pause before firing keys
        root.after(100, send_keys_now)

def send_keys_now():
    global typing_countdown
    pyautogui.write(typed_text, interval=0.05)                          #physically types each character onto the OS keyboard with 0.05s between keys
    status_label.config(text="Typed!", fg=THEME["green_fg"])
    root.after(1500, reset_countdown_flag)                              #keeps confirmation message visible for 1.5s before resuming live status

def reset_countdown_flag():
    global typing_countdown
    typing_countdown = False
    restore_window()

#LIVE TYPING WITH SHORT BUFFER MODE
#function that turns live typing on, or off if it is already running
def type_live():
    global typing_countdown
    #toggle off if already active or counting down
    if is_live_typing or live_after_id:                             #is live typing on, or is its countdown running?
        stop_live_typing()                                          #then turn it off
        return                                                      #and do nothing else
    if typing_countdown:                                            #a [T] countdown is running, leave it alone
        return

    typing_countdown = True                                         #stops the camera loop from changing the status text
    shrink_tab(show_video=True)                                     #small window that still shows the camera
    live_countdown_step(5)                                          #5-second countdown to switch to target window


#counts down one second at a time, then starts live typing
def live_countdown_step(seconds_left):
    global live_after_id                                            #saves the timer so we can cancel it
    if seconds_left > 0:                                            #still counting down
        #show the seconds left
        status_label.config(text=f"Live typing in {seconds_left}s...\nClick target app!", font=("Arial", 14, "bold"), fg=THEME["cyan"])
        #wait 1000ms (1 second), then run this again with one second less
        live_after_id = root.after(1000, live_countdown_step, seconds_left - 1)
    else:                                                           #countdown finished
        live_after_id = None                                        #no timer is waiting anymore
        start_live_typing_session()                                 #start typing


#switches live mode on and resets the buffer
def start_live_typing_session():
    global typing_countdown, is_live_typing, live_buffer_sign, live_buffer_count, last_typed_sign
    typing_countdown = False                                        #countdown is over
    is_live_typing = True                                           #live mode is now on
    live_buffer_sign = None                                         #no sign being held yet
    live_buffer_count = 0                                           #hold timer starts at zero
    last_typed_sign = None                                          #nothing typed yet


#switches live mode off and brings the full window back
def stop_live_typing():
    global typing_countdown, is_live_typing, live_after_id
    if live_after_id:                                               #if a countdown is still waiting
        root.after_cancel(live_after_id)                            #cancel it
        live_after_id = None                                        #and forget it
    typing_countdown = False                                        #no countdown anymore
    is_live_typing = False                                          #live mode is now off
    restore_window()                                                #back to the big window


#called once per camera frame while live typing is active
def live_typing_step():
    global typed_text, live_buffer_sign, live_buffer_count, last_typed_sign

    if not current_sign:                                            #hand left the view: unlock so a letter can repeat
        live_buffer_sign, live_buffer_count, last_typed_sign = None, 0, None#reset everything
        status_label.config(text="LIVE: show a sign\n(click here, then Esc to stop)", fg=THEME["yellow"])
        return                                                      #nothing to type

    if current_sign != live_buffer_sign:                            #new sign: restart the hold timer
        live_buffer_sign, live_buffer_count = current_sign, 0       #remember the new sign
    #count one more frame, but never go above the target
    live_buffer_count = min(live_buffer_count + 1, LIVE_BUFFER_TARGET)

    #show the sign and how long it has been held
    status_label.config(text=f"LIVE: {current_sign}  {live_buffer_count}/{LIVE_BUFFER_TARGET}\n(click here, then Esc to stop)", fg=THEME["green_fg"])

    #stop here if not held long enough, or if this sign was already typed
    if live_buffer_count < LIVE_BUFFER_TARGET or current_sign == last_typed_sign:
        return
    if root.focus_displayof() is not None:                          #never type into our own window
        status_label.config(text="LIVE: click target app!", fg=THEME["peach_fg"])
        return

    before = typed_text                                             #text before adding the sign
    add_current_sign()                                              #same spacing rules as the Add button
    pyautogui.write(typed_text[len(before):])                       #send only the new characters
    last_typed_sign = current_sign                                  #lock it so it is not typed again


#making a window
root = tk.Tk()                                                          #root is our window
root.title(f"Sign Language Translator  |  Active Model: {model_name}")  #shows winning model name in window title bar
root.configure(bg=THEME["base"])                                        #window background color
root.geometry("1280x720")

#opening window as maximized
if platform.system() == "Linux":
    root.attributes("-zoomed", True)
else:
    root.state("zoomed")                                                #works on windows

#top status banner showing live detected sign and confidence percentage
status_label = tk.Label(root, text="Waiting for hand...", font=("Arial", 18, "bold"), 
                        bg=THEME["crust"], fg=THEME["yellow"], pady=10)
status_label.pack(side=tk.TOP, fill=tk.X)                               #docks banner at top and stretches across full width (X-axis)

#bottom banner showing the compiled word/sentence built by the user
sentence_label = tk.Label(root, text="Compiled Text  ➔  [Empty]", font=("Arial", 16, "bold"), 
                          bg=THEME["crust"], fg=THEME["cyan"], pady=12, padx=15, justify="center")
sentence_label.pack(side=tk.BOTTOM, fill=tk.X)                          #docks banner at bottom and stretches across full width (X-axis)

#horizontal bar for 3 word suggestion buttons
suggestion_frame = tk.Frame(root, bg=THEME["mantle"], pady=6)
suggestion_frame.pack(side=tk.BOTTOM, fill=tk.X)

sugg_btn1 = tk.Button(suggestion_frame, text="[1]  ---", font=("Arial", 12, "bold"), 
                      bg=THEME["mantle"], fg=THEME["overlay"], state=tk.DISABLED, width=18, 
                      command=lambda: apply_suggestion(0))
sugg_btn1.pack(side=tk.LEFT, expand=True, padx=8, ipady=4)

sugg_btn2 = tk.Button(suggestion_frame, text="[2]  ---", font=("Arial", 12, "bold"), 
                      bg=THEME["mantle"], fg=THEME["overlay"], state=tk.DISABLED, width=18, 
                      command=lambda: apply_suggestion(1))
sugg_btn2.pack(side=tk.LEFT, expand=True, padx=8, ipady=4)

sugg_btn3 = tk.Button(suggestion_frame, text="[3]  ---", font=("Arial", 12, "bold"), 
                      bg=THEME["mantle"], fg=THEME["overlay"], state=tk.DISABLED, width=18, 
                      command=lambda: apply_suggestion(2))
sugg_btn3.pack(side=tk.LEFT, expand=True, padx=8, ipady=4)

#middle container holding the video feed on the left and button panel on the right
main_frame = tk.Frame(root, bg=THEME["base"], padx=15, pady=10)
main_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

#right sidebar frame for buttons
control_frame = tk.Frame(main_frame, bg=THEME["surface"], padx=25, pady=20)
control_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(15, 0))

#fixed black container on the left side to hold the camera display
video_container = tk.Frame(main_frame, bg="black")
video_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
video_container.pack_propagate(False)                                  #prevents video image from stretching container and pushing widgets off screen

camera_video = tk.Label(video_container, bg="black")
camera_video.pack(expand=True)                                          #centers the camera feed inside the black video_container

#sidebar title label
tk.Label(control_frame, text="Translator Controls", font=("Arial", 16, "bold"), 
         bg=THEME["surface"], fg=THEME["text"]).pack(pady=8)

#green button adds current detected sign to compiled word
add_btn = tk.Button(control_frame, text="Add Sign [Enter / S]", font=("Arial", 14, "bold"), 
                    bg=THEME["green_bg"], fg=THEME["green_fg"], width=22, command=add_current_sign)
add_btn.pack(pady=8, ipady=6)

#blue button adds a space between words
space_btn = tk.Button(control_frame, text="Add Space [Space]", font=("Arial", 14, "bold"), 
                     bg=THEME["blue_bg"], fg=THEME["blue_fg"], width=22, command=add_space)
space_btn.pack(pady=8, ipady=6)

#purple button deletes the last character
backspace_btn = tk.Button(control_frame, text="Backspace [BackSpace]", font=("Arial", 14, "bold"), 
                         bg=THEME["mauve_bg"], fg=THEME["mauve_fg"], width=22, command=backspace_text)
backspace_btn.pack(pady=8, ipady=6)

#red button clears the entire compiled sentence
clear_btn = tk.Button(control_frame, text="Clear All [DEL]", font=("Arial", 14, "bold"), 
                      bg=THEME["red_bg"], fg=THEME["red_fg"], width=22, command=clear_text)
clear_btn.pack(pady=8, ipady=6)

#orange button types the compiled word onto the OS keyboard after 5 seconds
type_btn = tk.Button(control_frame, text="Type to Keyboard [T]", font=("Arial", 14, "bold"), 
                     bg=THEME["peach_bg"], fg=THEME["peach_fg"], width=22, command=type_to_keyboard)
type_btn.pack(pady=8, ipady=6)

#cyan button types the compiled word onto the OS keyboard in real-time as you hold a sign steadily for 0.5 seconds
typelive_btn = tk.Button(control_frame, text="Live Type [L]", font=("Arial", 14, "bold"), 
                     bg=THEME["cyan_bg"], fg=THEME["cyan_fg"], width=22, command=type_live)
typelive_btn.pack(pady=8, ipady=6)



#dark grey button closes the window
quit_btn = tk.Button(control_frame, text="Quit [Esc]", font=("Arial", 14, "bold"), 
                     bg=THEME["quit_bg"], fg=THEME["quit_fg"], width=22, command=root.destroy)
quit_btn.pack(side=tk.BOTTOM, pady=10, ipady=6)

#handles keyboard shortcuts inside the tkinter window
def on_key_press(event):
    if is_live_typing or live_after_id:                                 #in live mode only L / Esc do anything
        if event.keysym in ("l", "L", "Escape"):
            stop_live_typing()
        return
    if event.keysym in ("Return", "KP_Enter", "s", "S"):                #Enter or S adds current sign to compiled text
        add_current_sign()
    elif event.keysym == "space":                                       #Spacebar adds a space between words
        add_space()
    elif event.keysym == "BackSpace":                                   #Backspace deletes last character
        backspace_text()
    elif event.keysym == "Delete":                                      #Delete clears the whole compiled text
        clear_text()
    elif event.keysym in ("t", "T"):                                    #T triggers 5-second countdown to type compiled word onto keyboard
        type_to_keyboard()
    elif event.keysym == "Escape":                                      #Escape closes the window
        root.destroy()
    elif event.keysym in ("1", "KP_1"):
        apply_suggestion(0)
    elif event.keysym in ("2", "KP_2"):
        apply_suggestion(1)
    elif event.keysym in ("3", "KP_3"):
        apply_suggestion(2)
    elif event.keysym in ("l", "L"):                                    #L triggers 5-second countdown to type compiled word onto keyboard
        type_live()

root.bind("<KeyPress>", on_key_press)

#function to update the camera frame and run live sign prediction
def update_frame():
    global current_sign, current_confidence
    success, img = cap.read()                                           #read the camera frame

    if success:
        hands, img = detector.findHands(img, draw=False)                #detect hand without drawing skeleton or box on the image

        if hands:
            points = hands[0]["lmList"]                                 #get the 21 landmark points of the detected hand

            #1. convert 21 points -> 42 normalized wrist coordinates to 123 upgraded geometric features
            raw_42 = normalize_landmarks(points)
            features_123 = upgrade_features(raw_42)

            #reshape into 2D numpy array [1 sample, 123 features] and predict probabilities
            input_data = np.array([features_123])
            probabilities = model.predict_proba(input_data)[0]          #array of probabilities for all classes
            best_index = int(np.argmax(probabilities))                  #index of the highest probability class
            predicted_label = str(model.classes_[best_index])           #letter/word name at that index
            current_confidence = probabilities[best_index] * 100        #confidence converted to percentage (0 to 100)

            #smooth prediction over last 10 frames so sign doesn't flicker while hand moves
            prediction_history.append(predicted_label)
            current_sign = Counter(prediction_history).most_common(1)[0][0]     #most frequent sign in last 10 frames

            if not typing_countdown and not is_live_typing:
                status_label.config(
                    text=f"Detected Sign: '{current_sign}'  |  Confidence: {current_confidence:.1f}%  (Press [Enter] or [S] to Add)",
                    fg=THEME["green_fg"]
                )
        else:
            prediction_history.clear()                                  #clear history when hand leaves camera view
            current_sign = ""
            current_confidence = 0.0
            if not typing_countdown and not is_live_typing:
                status_label.config(text="Waiting for hand...", fg=THEME["yellow"])

        if is_live_typing:
            live_typing_step()

        #make sure bottom compiled text wraps cleanly if a long sentence is built
        sentence_label.config(wraplength=max(root.winfo_width() - 40, 200))

        #code to resize window without changing aspect ratio of camera frame
        avail_w = video_container.winfo_width()
        avail_h = video_container.winfo_height()
        if avail_w > 10 and avail_h > 10:
            h, w = img.shape[:2]
            scale = min(avail_w / w, avail_h / h)
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(img, (new_w, new_h))

        #convert OpenCV BGR image -> RGB -> Pillow Image -> Tkinter PhotoImage
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_tk = ImageTk.PhotoImage(image=img_pil)
        camera_video.imgtk = img_tk
        camera_video.configure(image=img_tk)

    root.after(10, update_frame)                                        #updating frame after 10ms (loops function)

update_frame()                                                          #initial run for function to start camera loop
root.mainloop()                                                         #starts the tkinter gui event loop and keeps the window open until destroyed

cap.release()
cv2.destroyAllWindows()