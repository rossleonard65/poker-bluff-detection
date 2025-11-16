import os, json, re
from collections import defaultdict


metadata = {}
total_showdown_hands = 0
total_hands = 0

for folder in os.listdir("handhq"):

    if os.path.isdir(f"handhq/{folder}"):

        print("="*80)
        print(f"Starting to process folder 'handhq/{folder}'")
        print("="*80,'\n')
        
        showdown_hands = defaultdict(list)
        showdown_count = 0
        total_count = 0

        subfolders = [f.path for f in os.scandir(f"handhq/{folder}") if f.is_dir()]
        # This is just to extract the buy-in subfolder in each location
        
        buy_in = os.path.basename(subfolders[0])
        folder_count = 0
        
        for hand_history_file in os.listdir(f'{subfolders[0]}'):
            
            print(f"Processing hand history file '{hand_history_file}'")
            
            with open(f'{subfolders[0]}/{hand_history_file}', 'r') as f:
                content = f.read()
            
            hand_blocks = re.split(r'\[\d+\]\n', content)
            
            total_count += len(hand_blocks)
            folder_count += len(hand_blocks)
            
            for hand in hand_blocks:

                if " sm " in hand:
                    showdown_hands[f"{hand_history_file}"].append(hand)
                    showdown_count += 1
                    
        with open(f"data/showdown_hands/{folder}.json", "w") as f:
            json.dump(showdown_hands, f, indent=4)
        
        metadata[folder] = {
            "Total Hands Processed": folder_count,
            "Showdown Hands": showdown_count,
            "Showdown %": round(showdown_count/folder_count, 2) * 100,
            "Buy-In": buy_in 
        }
        
        total_hands += folder_count
        total_showdown_hands += showdown_count
              

    print("\n")


metadata["Overall"] = {
    "Total Hands Processed": total_hands,
    "Showdown Hands": total_showdown_hands,
    "Showdown %": round(total_showdown_hands/total_hands, 2) * 100,
} 

    
with open(f"data/showdown_hands/metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)
            