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


##### Conversation with Alessandra

She agreed that using poker footage would be a very complicated project. It would be technically "cool" but she would not reccomend it. The way we can score good points in our project is by doing the following:

- Feature engineering: By conducting in depth analysis of poker hand data, perhaps new features could be constructed that have not been explored before in research (eg, how long a player takes to make an action, )
- Explore the psychology of bluffing and see how this can be related to the features of our data. For example, if its been seen that people who are bluffing behave like X, and if we can replicate these features in our data and utilise them, that would be interesting
- Since we are not focused on a particular research area (like healthcare, finance, NLP, etc), we might have to go the extra mile to score well. This means not just training a single model on our data and sharing the accuracy. We should explore how SEVERAL different models perform on our data. We should conduct PCA and see which features are most important, and also experiment with many different combinations of features in the data. We should explore our data in GREAT detail and report the results of our analysis in our paper. We should not just build a classification model that predicts when a player is bluffing or not in a certain scenario, but we should also explore models that can do other things (eg, the player profiling idea, when would be a good idea for me to bluff? )
- The main thing is to have a hypothesis/assumption that you want to explore. This should be something that HAS NOT been explored before, based on existing literature/research. Your assumption 

Concerns:
- Maybe our data is not rich enough in features for this sort of model. All we really have is bet sizes and positions. We dont have features such as time taken to make an action
- Review of the existing literature is critical to understand what has been done before in the field of bluff detection