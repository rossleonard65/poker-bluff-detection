# Poker Bluff Detection Using Machine Learning

## Overview

This project investigates whether machine learning models can distinguish **bluff bets** from **value bets** in No-Limit Texas Hold'em poker.

Starting from 21 millions raw online poker hand logs, I developed a complete data science pipeline that:

- Parses raw hand history logs
- Engineers player, betting, and board texture features
- Estimates hand strength using Monte Carlo simulation
- Labels betting decisions as bluffs or value bets
- Trains and evaluates multiple machine learning models, including XGBoost and a hybrid CNN–GRU–MLP architecture

The project was completed as my final-year dissertation for a BSc in Data Science & Artificial Intelligence.


## Project Structure

scripts/
- Dataset parsing and feature engineering

src/
- Machine learning experiments and training

notebooks/
- Exploratory analysis and evaluation

models/
- Figures and model architecture

clustering/
- A brief analysis of player profiles using clustering

docs/
- Project proposal and documentation


## Data Processing Pipeline

The dataset is constructed through the following stages:

1. Extract showdown hands
2. Parse player and hand information
3. Calculate player statistics
4. Estimate hand strength using Monte Carlo simulation
5. Generate engineered features
6. Label betting actions as bluffs or value bets
7. Produce the final modelling dataset



## Results

Several machine learning approaches were evaluated, including:

- XGBoost baseline
- Hybrid CNN–GRU–MLP neural network
- Feature ablation studies
- Dataset filtering experiments

Performance was assessed using both ROC AUC and an expected-value (EV) metric tailored to poker decision making.