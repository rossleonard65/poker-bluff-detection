import re
import ast
from typing import List, Dict, Any
from pathlib import Path
import os


class PokerHandParser:
    """Parser for poker hand history files."""
    
    def __init__(self, filepath: str):
        self.filepath = Path(filepath)
        self.hands = []
        
        with open(self.filepath, 'r') as f:
            self.content = f.read()
    

    def parse_file(self) -> List[Dict[str, Any]]:
        """Parse the entire file and return a list of hand dictionaries."""
        
        # Split content by hand number markers [1], [2], etc.
        hand_blocks = re.split(r'\[\d+\]\n', self.content)
        
        # Remove empty first element if file starts with [1]
        if hand_blocks and not hand_blocks[0].strip():
            hand_blocks = hand_blocks[1:]
        
        for block in hand_blocks:
            if block.strip():
                hand_data = self._parse_hand_block(block)
                if hand_data:
                    self.hands.append(hand_data)
        
        return self.hands
    
    
    def get_showdown_hands(self) -> List[str]:
        
        """Parse the entire file and return a list of hand dictionaries."""
        
        # Split content by hand number markers [1], [2], etc.
        hand_blocks = re.split(r'\[\d+\]\n', self.content)
        
        # Remove empty first element if file starts with [1]
        if hand_blocks and not hand_blocks[0].strip():
            hand_blocks = hand_blocks[1:]
        
        for block in hand_blocks:
            if block.strip():
                showdown_check = self._check_for_showdown(block)
                if showdown_check:
                    self.hands.append(block)
        
        return self.hands
    
        
        
    def _check_for_showdown(self, block: str) -> bool:
        
        showdown = False
        
        for line in block.strip().split('\n'):
            line = line.strip()
            if not line or '=' not in line:
                continue
            
            key, value = line.split('=', 1)
            
            if key.strip() != "actions":
                continue
                
            action_list = ast.literal_eval(value)

            showdown = any(" sm " in action for action in action_list)
            
        return showdown
        
    
    def _parse_hand_block(self, block: str) -> Dict[str, Any]:
        """Parse a single hand block into a dictionary."""
        hand_data = {}
        
        for line in block.strip().split('\n'):
            line = line.strip()
            if not line or '=' not in line:
                continue
            
            # Split on first '=' only
            key, value = line.split('=', 1)
            key = key.strip()
            value = value.strip()
            
            # Parse the value
            hand_data[key] = self._parse_value(value)
        
        return hand_data
    
    def _parse_value(self, value: str) -> Any:
        """Parse a value string into appropriate Python type."""
        value = value.strip()
        
        # Boolean
        if value.lower() in ('true', 'false'):
            return value.lower() == 'true'
        
        # String (remove quotes)
        if value.startswith("'") and value.endswith("'"):
            return value[1:-1]
        
        # List
        if value.startswith('[') and value.endswith(']'):
            return self._parse_list(value)
        
        # Number (int or float)
        try:
            if '.' in value:
                return float(value)
            return int(value)
        except ValueError:
            pass
        
        # Return as string if nothing else matches
        return value
    
    def _parse_list(self, list_str: str) -> List[Any]:
        """Parse a list string into a Python list."""
        # Remove brackets
        inner = list_str[1:-1].strip()
        
        if not inner:
            return []
        
        # Split by comma, handling quoted strings
        elements = []
        current = []
        in_quotes = False
        
        for char in inner + ',':
            if char == "'" or char == '"':
                in_quotes = not in_quotes
                current.append(char)
            elif char == ',' and not in_quotes:
                element = ''.join(current).strip()
                if element:
                    elements.append(self._parse_value(element))
                current = []
            else:
                current.append(char)
        
        return elements
    
    def filter_hands(self, filter_func) -> List[Dict[str, Any]]:
        """
        Filter hands using a custom filter function.
        
        Args:
            filter_func: A function that takes a hand dict and returns True/False
        
        Returns:
            List of hands that pass the filter
        """
        return [hand for hand in self.hands if filter_func(hand)]
    
    def save_filtered_hands(self, filtered_hands: List[Dict[str, Any]], 
                           output_path: str):
        """Save filtered hands to a new file."""
        with open(output_path, 'w') as f:
            for i, hand in enumerate(filtered_hands, 1):
                f.write(f'[{i}]\n')
                for key, value in hand.items():
                    f.write(f'{key} = {self._format_value(value)}\n')
                f.write('\n')
    
    def _format_value(self, value: Any) -> str:
        """Format a value for writing back to file."""
        if isinstance(value, bool):
            return str(value).lower()
        elif isinstance(value, str):
            return f"'{value}'"
        elif isinstance(value, list):
            formatted_items = [self._format_value(item) for item in value]
            return '[' + ', '.join(formatted_items) + ']'
        else:
            return str(value)


def old_main():
    # Example usage
    parser = PokerHandParser('poker_hands.txt')
    
    # Parse all hands
    hands = parser.parse_file()
    print(f"Parsed {len(hands)} hands")
    
    # Define your custom filter function here
    def my_filter(hand):
        """
        Example filter: Keep only hands with winnings > 0 for player 3
        Modify this function to implement your filtering logic
        """
        winnings = hand.get('winnings', [])
        if len(winnings) > 2:
            return winnings[2] > 0
        return False
    
    # Apply filter
    filtered = parser.filter_hands(my_filter)
    print(f"Filtered to {len(filtered)} hands")
    
    # Save filtered hands
    if filtered:
        parser.save_filtered_hands(filtered, 'filtered_hands.txt')
        print("Saved filtered hands to 'filtered_hands.txt'")



def process_folder(folder_path):
    
    for file in os.listdir(folder_path):
        hands = filter_data(f"{folder_path}/{file}")
        

def filter_data(file_path : str = "abs NLH handhq_1-OBFUSCATED.phhs", save_output : bool = False):
    # Example usage
    parser = PokerHandParser(file_path)
    
    # Parse all hands
    hands = parser.parse_file()
    print(f"Found {len(hands)} hands")
    
    all_hands = "\n".join(hands)
    
    if save_output:
        with open('filtered_hands.phhs', "w") as f:
            f.write(all_hands)
    
    return all_hands





if __name__ == '__main__':
    
    
    
    filter_data()