import os, json, re
from collections import defaultdict


def extract_dealer_revealed_hands():
    """
    Parse our data to locate hands where the dealer reveals the players hands while dealing - preferably identifying those that DO NOT go to showdown. These are likely
    to contain hands that could have bluffs
    
    We document the distribution of counts of hands that the dealer reveals, and also construct a new dataset of hands that were revealed but did not go to showdown
    """

    deal_hand_pattern = r'd dh p[1-9]\\s(?:[2-9TJQKA][cdhs]){2}'

    dealer_reveal_distribution = defaultdict(int)

    dealer_reveals_and_showdown = 0
    dealer_doesnt_reveal_but_showdown = 0
    dealer_reveals_no_showdown = 0
    dealer_doesnt_reveal_and_no_showdown = 0


    target_dataset = []

    for folder in os.listdir("handhq"):

        if os.path.isdir(f"handhq/{folder}"):

            print("="*80)
            print(f"Processing folder 'handhq/{folder}'")
            print("="*80)
            
            subfolders = [f.path for f in os.scandir(f"handhq/{folder}") if f.is_dir()]
            # This is just to extract the buy-in subfolder in each location
                
            for hand_history_file in os.listdir(f'{subfolders[0]}'):
                
                with open(f'{subfolders[0]}/{hand_history_file}', 'r') as f:
                    content = f.read()
                
                hand_blocks = re.split(r'\[\d+\]\n', content)
            
                for hand in hand_blocks:
                    
                    dealt_hands = re.findall(deal_hand_pattern, hand)
                    dealt_hand_count = len(dealt_hands)
                    
                    dealer_reveal_distribution[dealt_hand_count] += 1

                    if " sm " in hand:
                        
                        if dealt_hands:
                            # nothing new here
                            dealer_reveals_and_showdown += 1
                            
                        else:
                            dealer_doesnt_reveal_but_showdown += 1
                            
                    else:
                        if dealt_hands:
                            # in this case, we have dealt cards and no showdown - this is what we want
                            dealer_reveals_no_showdown += 1
                            target_dataset.append(hand)
                        
                        else:
                            dealer_doesnt_reveal_and_no_showdown += 1

    metadata = {
        "dealer_reveals_and_showdown": dealer_reveals_and_showdown,
        "dealer_doesnt_reveal_but_showdown": dealer_doesnt_reveal_but_showdown,
        "dealer_reveals_no_showdown": dealer_reveals_no_showdown,
        "dealer_doesnt_reveal_and_no_showdown": dealer_doesnt_reveal_and_no_showdown
    }

    with open("new_meta.json", "w") as f:
        json.dump(metadata, f, indent=4)
        
    with open(f"dealer_reveal_distribution.json", "w") as f:
        json.dump(dealer_reveal_distribution, f, indent=4)
        
    with open("target_dataset.json", "w") as f:
        json.dump(target_dataset, f, indent=4)
            
    return


if __name__ == "__main__":
    print()