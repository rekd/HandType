#create venv in python 3.12.0
#pip install mediapipe opencv-python cvzone tkinter numpy csv matplotlib scikit-learn pandas pillow pyautogui
import cv2      
from cvzone.HandTrackingModule import HandDetector      #libs for computervision
import csv                                              #deal with csv files
import os                                               #let python access OS
import platform                                         #lib to get the type of OS
import tkinter as tk                                    #gui lib
from tkinter import messagebox                          #imports popup dialog boxes for warnings/errors
from PIL import Image, ImageTk                          #imports Pillow library to convert OpenCV images into Tkinter-compatible images 
import numpy as np

#cv2 displayes images in form of numpy array pixels and image converts it into standard PIL image object which Imagetk integrates into tkinter library



#prompt for data collection for a specific letter or word (string)
LETTER = "A"                                                #assigning initial letter to be displayed
#oldcode -  LETTER = input("Enter the letter to collect data for (CASE SENSITIVE, e.g., A, B): ").strip()       #stripping to remove any leading or trailing whitespace from the input which might cause errors




if platform.system() == "Windows":              #for windows we are using CAP_DSHOW to use windows camera driver instead of default as it is faster and more reliable for windows
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)     #selecting camera id 0
else:
    cap = cv2.VideoCapture(0)                   #for linux as linux doesn't have CAP_DSHOW we are using default camera driver
#cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)    




detector = HandDetector(    
    maxHands=1,                 #only 1 hand used

    staticMode=False,           #video tracking mode (tracks between frames)
    modelComplexity=1,          #uses the full landmark model for better precision
    detectionCon=0.7,           #70% confidence required to detect palm
    minTrackCon=0.7             #70% confidence required to keep tracking fingers
    )             
savecounter = 0                                 #counter for number of samples saved
auto_record = False                             #a flag for whether to auto or manually catch samples
current_points = None                           #stores the 21 hand landmarks of the current frame so the Save button can access them 
display_points = None                           #holds smoothed pixel coordinates for drawing on screen only



#path to the sample csv file
base_dir = os.path.dirname(os.path.abspath(__file__))      #get the directory of the current file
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
        row.extend([px - base_x, py - base_y])      #.extend extends list to next indexes and we do this to make the coordinates relative to the wrist (point 0) 




    #scale invariance (so hand distance from camera doesn't matter)
    max_val = max(map(abs, row)) or 1               #map applies absolute to whole row so values postive then max chooses max value from rows
    #checks for maximuum value in the row and if max_val is 0 then it will be set to 1 to avoid division by zero error
    return [round(val / max_val, 4) for val in row]     #dividing by the largest absolute coordinate value forces all points into the [-1.0, 1.0] range




# 
def count_existing_samples(target_letter):
    if not os.path.exists(csv_file):                    #checks if csv file already exists
        return 0                                        #if it doesnt return 0
    with open(csv_file, mode="r", newline="") as f:     #open csv file in read moad 
        return sum(1 for row in csv.reader(f) if row and row[0] == target_letter)   #returns the current number of samples for a 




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
                # .get(key,defaultval) for dictionary


    if not counts:                                      #if dictionary empty return none (csv exits but 0 content)
        return "Saved Samples: None yet"                 
    summary = "  |  ".join(f"{keylabel}: {counts[keylabel]}" for keylabel in sorted(counts))     #sorts letters alphabetically and joins them as "A: 100  |  B: 100"
    return f"Saved Samples  ➔  {summary}"               #returns string for summary of the data




#THEME DICTIONARY PALLETE
THEME = {
    "base": "#1e1e2e",           #main window background
    "mantle": "#181825",         #text box background
    "crust": "#11111b",          #top banner and bottom summary bar
    "surface": "#252538",        #control panel / sidebar
    "surface_light": "#313244",  #active borders and subtle highlights
    "text": "#cdd6f4",           #main text
    "subtext": "#a6adc8",        #secondary text
    "overlay": "#585b70",        #muted text

    # Action buttons (dark-tinted background with pastel text)
    "green_bg": "#233d34", "green_fg": "#a6e3a1",   #set letter [Enter]
    "peach_bg": "#4a3328", "peach_fg": "#fab387",   #save sample [S]
    "blue_bg": "#263b52",  "blue_fg": "#89b4fa",    #start auto-record
    "red_bg": "#4d232e",   "red_fg": "#f38ba8",     #delete / stop auto-record
    "mauve_bg": "#3f2d4e", "mauve_fg": "#cba6f7",   #undo last [Backspace]
    "quit_bg": "#313244",  "quit_fg": "#cdd6f4",    #quit [Esc]

    # Accents
    "cyan": "#89dceb",           #summary text highlight
    "yellow": "#f9e2af",         #standby and warnings
}




#changing the letter for which we are taking samples
def set_active_letter():
    global LETTER, savecounter, auto_record             #imports names as global in the function 
    new_val = letter_entrybox.get().strip()                #gets new string from the message input box in window
    if not new_val:                                     #if not entered then prompt message
        messagebox.showwarning("Warning", "Please enter a letter!")     #messsagebox lib used to show warning box
        return                                          
    LETTER = new_val                                    #set the letter to the new one now
    auto_record = False                                 #autorecord made false cuz if the user was autorecording and changes the letter it turns off
    auto_btn.config(text="Start Auto-Record", bg=THEME["blue_bg"], fg=THEME["blue_fg"])             #button reset to the one for starting autorecord
    savecounter = count_existing_samples(LETTER)        #store count of existing samples for current letter in savecounter
    status_label.config(text=f"Letter: '{LETTER}' | Saved: {savecounter} (Hold [S] or Click Save)")  #text label to be displayed updated using .config tkinter
    summary_label.config(text=get_all_counts_text())    #refreshes the bottom summary bar text
    deleteALL_btn.config(text=f"Delete ALL '{LETTER}' [DEL]")
    root.focus_set()                                    #moves keyboard focus out of the text box back to the main window so pressing [S] saves samples instead of typing [S] into the box





def save_current_sample():
    global savecounter                                  #imports savecounter
    if current_points is not None:                      #checks if points are being captured and only adds the sample if they are
        #normalize the 21 points into 42 numbers and save to CSV
        features = normalize_landmarks(current_points)
        with open(csv_file, mode="a", newline="") as f:         #appends the new data (features list) to the existing csv file instead of overwriting it
            writer = csv.writer(f)
            writer.writerow([LETTER] + features)
        savecounter += 1                                        #save counter increment by 1 and prompted
        print(f"Saved {LETTER}: {savecounter}")
        status_label.config(text=f"Letter: '{LETTER}' | Saved: {savecounter} (Hold [S] or Click Save)")  # 
        summary_label.config(text=get_all_counts_text())        # 



#function to delete all samples for a letter
def delete_samples():
    global savecounter


    if not os.path.exists(csv_file) or savecounter == 0:                    #checks and throws error if csv file not exists or no samples saved for current letter
        return  messagebox.showwarning("Warning", "No samples exist!!")


    confirm = messagebox.askyesno("Confirm Delete", f"Delete ALL {savecounter} samples for '{LETTER}'?")    #asks for confirmation
    if not confirm:
        return


    with open(csv_file, mode = "r", newline="") as f:       #reads file and saves rows that arent LETTER
        reader = csv.reader(f)
        kept_rows = [row for row in reader if row and row[0] != LETTER]


    with open(csv_file, mode="w", newline="") as g:         #rewrite file from scratch from saved rows
        writer = csv.writer(g)
        writer.writerows(kept_rows)


    savecounter = count_existing_samples(LETTER)        #store count of existing samples for current letter in savecounter
    status_label.config(text=f"Letter: '{LETTER}' | Saved: {savecounter} (Hold [S] or Click Save)")  #text label to be displayed updated using .config tkinter
    summary_label.config(text=get_all_counts_text())    #refreshes the bottom summary bar text
    root.focus_set()                                    #moves keyboard focus out of the text box back to the main window so pressing [S] saves samples instead of typing [S] into the box



#function for undo here
def undo_lastsample():
    global savecounter
    if not os.path.exists(csv_file) or savecounter == 0:                    #checks and throws error if csv file not exists or no samples saved for current letter
        return  messagebox.showwarning("Warning", "No samples exist!!")
    
    with open(csv_file, mode = "r", newline="") as f:       #reads file and sets last row to null then save kept rows
            reader = csv.reader(f)
            if reader:
                kept_rows = [row for row in reader if row]
                kept_rows.pop()
    with open(csv_file, mode="w", newline="") as g:         #rewrite file from scratch from saved rows
            writer = csv.writer(g)
            writer.writerows(kept_rows)
                
    savecounter = count_existing_samples(LETTER)        #store count of existing samples for current letter in savecounter
    status_label.config(text=f"Letter: '{LETTER}' | Saved: {savecounter} (Hold [S] or Click Save)")  #text label to be displayed updated using .config tkinter
    summary_label.config(text=get_all_counts_text())    #refreshes the bottom summary bar text
    root.focus_set()                                    #moves keyboard focus out of the text box back to the main window so pressing [S] saves samples instead of typing [S] into the box
    



def toggle_auto_record():
    global auto_record                                  #imports autorecord variable
    auto_record = not auto_record                       #switches it from true to false // or false to true depending on previous toggle 
    if auto_record:                                     
        auto_btn.config(text="STOP Auto-Record", bg=THEME["red_bg"], fg=THEME["red_fg"])          #red/crimson button if autorecording
    else:                                               
        auto_btn.config(text="Start Auto-Record", bg=THEME["blue_bg"], fg=THEME["blue_fg"])         #blue button if not autorecording




#making a window
root = tk.Tk()                                          #root is out window
root.title("Data Collection")                           #title of window
root.configure(bg=THEME["base"])                        #window background color
root.geometry("1280x720")


#opening window as maximized
if platform.system() == "Linux":
    root.attributes("-zoomed", True)
else:
    #works on windows 
    root.state("zoomed")



savecounter = count_existing_samples(LETTER)            #ssaving count of existing samples to a counter variable





#creates the top status banner showing the active letter and its saved sample count
status_label = tk.Label(root, text=f"Letter: '{LETTER}' | Saved: {savecounter} (Hold [S] or Click Save)", font=("Arial", 18, "bold"), bg=THEME["crust"], fg=THEME["green_fg"], pady=10)                
status_label.pack(side=tk.TOP, fill=tk.X)               #docks the status banner at the top and stretches it across the full width (X-axis)



#summary widget label at bottom of the window
summary_label = tk.Label(root, text=get_all_counts_text(), font=("Arial", 12, "bold"), bg=THEME["crust"], fg=THEME["cyan"], pady=10, padx=15, justify="center")
summary_label.pack(side=tk.BOTTOM, fill=tk.X)           #docks the status banner at the bottom and stretches it across the full width (X-axis)



#in tkinter frame is used as a container to contain other stuff, here we pack control frame and video frame in it,
#which is the middle container that holds the video feed and the right-hand button panel
#main window frame in diff color (just for aesthetics) 
main_frame = tk.Frame(root, bg=THEME["base"], padx=15, pady=10)
main_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True) #expands to fill all remaining space between top and bottom bars, .both stterches both x & y



#a frame in diff color (just for aesthetics) for the background of buttons and text box
control_frame = tk.Frame(main_frame, bg=THEME["surface"], padx=25, pady=20)
control_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(15, 0))  #docks sidebar to the right and stretches it vertically (Y-axis)



#creating a fixed black container on the left side to hold the camera display
video_container = tk.Frame(main_frame, bg="black")
video_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)   #fills all remaining space on the left side of main_frame
video_container.pack_propagate(False)                   #prevents the video image from stretching the container and pushing other widgets off screen


camera_video = tk.Label(video_container, bg="black")
camera_video.pack(expand=True)                           #centers the camera feed label inside the black video_container




#'Enter Letter:' label and text input box inside the right-hand sidebar
tk.Label(control_frame, text="Enter Letter:", font=("Arial", 16, "bold"), bg=THEME["surface"], fg=THEME["text"]).pack(pady=8)



letter_entrybox = tk.Entry(control_frame, font=("Arial", 22, "bold"), width=15, justify="center",
                           bg=THEME["mantle"], fg=THEME["cyan"], insertbackground=THEME["cyan"],
                           highlightthickness=1, highlightbackground=THEME["surface_light"])            #entrybox width in characters
letter_entrybox.insert(0, LETTER)                          #pre-fills the text box at character index 0 with the A
letter_entrybox.pack(pady=8, ipady=5)                       #packs the text box with 8px outer vertical spacing and 5px inner height padding



#green button calls set_active_letter when clicked
set_btn = tk.Button(control_frame, text="Set Letter [Enter]", font=("Arial", 14, "bold"), bg=THEME["green_bg"], fg=THEME["green_fg"], width=20, command=set_active_letter)
set_btn.pack(pady=10, ipady=6)                           



#orange button calls save_current_sample when clicked
save_btn = tk.Button(control_frame, text="Save Sample [S]", font=("Arial", 14, "bold"), bg=THEME["peach_bg"], fg=THEME["peach_fg"], width=20, command=save_current_sample)
save_btn.pack(pady=10, ipady=6)                       



#blue button toggles auto samples on/off
auto_btn = tk.Button(control_frame, text="Start Auto-Record", font=("Arial", 14, "bold"), bg=THEME["blue_bg"], fg=THEME["blue_fg"], width=20, command=toggle_auto_record)
auto_btn.pack(pady=10, ipady=6)                         


#red button to delete all samples
deleteALL_btn = tk.Button(control_frame, text=f"Delete ALL '{LETTER}' [DEL]", font=("Arial", 14, "bold"), bg=THEME["red_bg"], fg=THEME["red_fg"], width=20, command=delete_samples)
deleteALL_btn.pack(pady=10, ipady=6)                         


#undo button to delete last sample
undo_btn = tk.Button(control_frame, text=f"Undo Last [Backspace]", font=("Arial", 14, "bold"), bg=THEME["mauve_bg"], fg=THEME["mauve_fg"], width=20, command=undo_lastsample)
undo_btn.pack(pady=10, ipady=6) 


#dark grey button closes the window (root.destroy) when clicked 
quit_btn = tk.Button(control_frame, text="Quit (Esc)", font=("Arial", 14, "bold"), bg=THEME["quit_bg"], fg=THEME["quit_fg"], width=20, command=root.destroy)
quit_btn.pack(side=tk.BOTTOM, pady=10, ipady=6)         




#handles keyboard shortcuts (s to save, esc to quit) inside the tkinter window
def on_key_press(event):


    if event.keysym in ("Return", "KP_Enter"):          #Return is main Enter key and KP_Enter is numpad Enter key (checked first so it works while typing in the box)
        set_active_letter()                             #sets the new letter and moves focus back to root window
        return


    if root.focus_get() == letter_entrybox:                #checks if the user is currently typing inside the letter_entry text box
        return                                          #if typing then does nothing, ignore shortcut S
    
    #oldcode -  key = cv2.waitKey(1)               #waitkey is used to capture the key pressed by the user and 1 means we are waiting for 1 millisecond for a key press
    #oldcode -  if key == 27:  #key is 27 as it is esc and esc quits our program otherwise it loops forever
    #oldcode -       break


    if event.keysym == "Escape":                        #if the Escape key is pressed (keysym is string attribute of event being done) 
        root.destroy()                                  #close the Tkinter window and exit the loop 


    #oldcode -  if (key & 0xFF) in (ord("s"), ord("S")) and hands:      #ord returns ascii for letter


    elif event.keysym in ("s", "S"):                    #if [S] or [S] key is pressed (or held down)
        save_current_sample()                           #save the current hand landmarks to the csv


    elif event.keysym == "Delete":
        delete_samples()


    elif event.keysym == "BackSpace":
        undo_lastsample()





root.bind("<KeyPress>", on_key_press)                   #binds any keyboard key press on the window to the on_key_press function
camera_video.bind("<Button-1>", lambda e: root.focus_set())  #clicking the video feed removes cursor focus from the text entry box




#oldcode -  while True:
def update_frame():                                     #function to update the frame and make checks
    global current_points, display_points                              # 
    success, img = cap.read()   #read the camera frame
    #oldcode -  if not success:
    #oldcode -      break                  #if camera frame cant be read we will break out of loop
    if success:                                         # 
        hands, img = detector.findHands(img, draw=False)        #draw=False means we are not drawing the pink box and green dots on the hand as we will draw our own skeleton instead



        if hands:
            points = hands[0]['lmList']     #we are only using 1 hand so we take the first hand detected and get its landmark points
            current_points = points                     #stores the RAW 21 points so save_current_sample() saves original data

            # Convert (x, y) to a numpy array for visual smoothing
            raw_pixels = np.array([[p[0], p[1]] for p in points], dtype=np.float32)

            if display_points is None:
                display_points = raw_pixels
            else:
                #60% current frame + 40% previous frame (kills micro-jitters without any noticeable lag)
                display_points = 0.60 * raw_pixels + 0.40 * display_points

            pts_draw = display_points.astype(int)

            # Draw your custom skeleton using smoothed display points
            for a, b in BONES:
                cv2.line(img, tuple(pts_draw[a]), tuple(pts_draw[b]), (255, 255, 255), 3)
            for pt in pts_draw:
                cv2.circle(img, tuple(pt), 5, (0, 0, 255), cv2.FILLED)

            if auto_record:                             #checking if autorecord true 
                save_current_sample()                   #if true then save current sample automatically (function will loop later)
        else:                                           
            current_points = None                       #if not hands then no current points, clears val
            display_points = None                       #reset smoothing when hand leaves camera



        #display status on screen
        #oldcode -  cv2.putText(img, f"Letter: '{LETTER}' | Saved: {savecounter} (Hold [S] to save)",   #put a string showing status of data collection on the camera screen
        #oldcode -              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        #oldcode -  cv2.imshow("Data Collection", img)          #show image in a window called data collection and



        #making sure summary label doesnt clip out of the screen edges
        summary_label.config(wraplength=max(root.winfo_width() - 40, 400))  




        #code to resize window without changing aspect ratio of camera frame
        avail_w = video_container.winfo_width()         #available width for frame (exact width of video container)
        avail_h = video_container.winfo_height()        #available height for frame (exact height of video container)
        if avail_w > 10 and avail_h > 10:               #ensures window has finished initializing its dimensions before resizing 
            h, w = img.shape[:2]                        #getting existing dimensions of original image


            #every OpenCV image (img) is a 3D NumPy array with .shape equal to (height, width, channels) and above code returns first two only by slicing
            
            scale = min(avail_w / w, avail_h / h)       #get the minimum value of relative scale of how large or small is the available space compared to existing dimensions (largest multiplier without stretching or compressing image)
            new_w, new_h = int(w * scale), int(h * scale)   #new height and width dimensions by multiplying original with same scale
            img = cv2.resize(img, (new_w, new_h))       #rescale camera feed (img) to new dimensions


        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  #cv2 show image in bgr and tkinter in rgb so we flip it
        img_pil = Image.fromarray(img_rgb)              #converting image to a pillow image
        img_tk = ImageTk.PhotoImage(image=img_pil)      #pillow image as a photo frame for tkinter library
        camera_video.imgtk = img_tk                      #storing it as a label as reference to the image so python doesn't erase it
        camera_video.configure(image=img_tk)             #updates the video_label widget to display the new camera frame



    root.after(10, update_frame)                        #updating frame after 10ms (loops function)




update_frame()                                          #initial run for function to start camera loop
root.mainloop()                                         #starts the tkinter gui event loop and keeps the window open until destroyed



cap.release()
cv2.destroyAllWindows()