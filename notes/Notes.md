### Project notes

A space to record any important details regarding any aspect of the project.



##### The data

Important to note that the 'seats' list, 'players' list, 'winnings' list and 'starting_stacks' list all correspond positionally. That is, player X at position Y on the table with stack Z will always have position i in all three lists for each hand. For example, player 'Ross' sitting in seat 5 with 100 in his stack, when playing a hand from the Small Blind will ALWAYS have his data stored at index = 0 in these three lists. The order of the lists are (SB, BB, UTG, MID, CO, D) or (p1, p2, p3, p4, p5, p6) when refering to the 'actions', for a six handed game

Main takeaway is that the data in our arrays correspond to the players in this way -> (SB, BB, UTG, MID, CO, D) or (p1, p2, p3, p4, p5, p6), p = position, not player

Example:

Kevin, in seat 5, from position 3/small blind won this hand:

blinds_or_straddles = [5, 10, 0 (Kev), 0, 0, 0]
starting_stacks = [2094.90, 1957.50, 1177 (Kev), 1793.50, 1937.50, 1485]
actions = ['d dh p1 ????', 'd dh p2 ????', 'd dh p3 ????', 'd dh p4 ????', 'd dh p5 ????', 'd dh p6 ????', 'p3 (Kev) cbr 35', 'p4 f', 'p5 f', 'p6 f', 'p1 f', 'p2 f']
players = ['Ross', 'Eoin', 'Kevin', 'Sean', 'Luke', 'Leah']
seats = [3, 4, 5 (Kev), 6, 1, 2]      -> This is not to be confused with position. A player always stays in the same seat, but changes position every hand
winnings = [0, 0, 40 (Kev), 0, 0, 0]