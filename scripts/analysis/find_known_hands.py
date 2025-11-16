"""
A script to investigate whether there are any hands in our dataset where we know what cards all players have
"""

import os, json, re
from collections import defaultdict


metadata = {}
total_known_hands = 0
total_hands = 0



for folder in os.listdir("handhq"):

    if os.path.isdir(f"handhq/{folder}"):

        print("="*80)
        print(f"Starting to process folder 'handhq/{folder}'")
        print("="*80,'\n')
        
        subfolders = [f.path for f in os.scandir(f"handhq/{folder}") if f.is_dir()]
        # This is just to extract the buy-in subfolder in each location
            
        for hand_history_file in os.listdir(f'{subfolders[0]}'):
            
            with open(f'{subfolders[0]}/{hand_history_file}', 'r') as f:
                content = f.read()
            
            hand_blocks = re.split(r'\[\d+\]\n', content)
           
            for hand in hand_blocks:

                if "'d dh p1 ????'" not in hand:
                    # We should know the cards here:
                    total_known_hands += 1
                    
                    
                else:
                    total_hands += 1
                    

    print("\n")


print(f"Total count of all hands: {total_hands}")
print(f"Count of hands where cards are revealed: {total_known_hands}")

metadata = {
    "Total Hands Processed": total_hands,
    "Total Known Hands":total_known_hands
} 

    
with open(f"known_hand_metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)
            