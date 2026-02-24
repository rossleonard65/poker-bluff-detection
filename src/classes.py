import numpy as np

class Player:
    
    def __init__(self, id: str, buy_in: float):
        self.id = id
        self.hand = set()
        self.stack = buy_in
        return
        

class Table:
    
    def __init__(self, id, players: list[Player]):
        self.id = id
        self.players = players
        return
        
        
    def add_new_player(self, new_player: Player):
        self.players.append(new_player)
    
    
    def remove_player(self, player_to_remove: Player):
        self.players.remove(player_to_remove)
    
    
    
class Hand():

    def __init__(self, cards):
        return


class Deck():
    
    def __init__(self):
        
        suits = ["H", "D", "S", "C"]
        values = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]

        self.deck = [f"{v}{s}" for s in suits for v in values]
    
    def __str__(self):
        return self.deck
        
        
if __name__ == "__main__":
    deck = Deck()
    
    print(deck)