import os
import urllib.request
#helper script for pulling data for word prediction

base_dir = os.path.dirname(os.path.abspath(__file__))
words_file = os.path.join(base_dir, "data", "words.txt")

#url for Google's top 10,000 most common english words on GitHub
URL = "https://raw.githubusercontent.com/first20hours/google-10000-english/master/google-10000-english-usa.txt"

def pull_words():
    print("Downloading frequency dictionary from GitHub...")
    try:
        urllib.request.urlretrieve(URL, words_file)
        
        #read words, convert to uppercase, filter words shorter than 2 letters (except 'A' and 'I')
        with open(words_file, "r", encoding="utf-8") as f:
            words = [line.strip().upper() for line in f if line.strip()]

        #add essential ASL conversational phrases to the very top so they get top priority
        essential_asl = [
            "HELLO", "PLEASE", "THANK", "THANKS", "SORRY", "YES", "NO", "OKAY",
            "HELP", "NAME", "NICE", "MEET", "GOODBYE", "WELCOME", "AGAIN", "FINE"
        ]
        
        #combine essential words first, then frequency list (removing duplicates)
        combined_words = []
        seen = set()
        for w in (essential_asl + words):
            if w not in seen and (len(w) > 1 or w in ("A", "I")):
                combined_words.append(w)
                seen.add(w)

        #save clean, uppercase list to data/words.txt
        with open(words_file, "w", encoding="utf-8") as f:
            f.write("\n".join(combined_words) + "\n")

        print(f"[SUCCESS] Downloaded and formatted {len(combined_words)} words into: {words_file}")
        success= True
    except Exception as e:
        print(f"[ERROR] Could not download dictionary: {e}")
        success = False
    return success