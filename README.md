# Bluff Detection with Machine Learning

## Overview
This project builds a machine learning pipeline to detect bluffing behaviour from poker hand histories.

The scripts process raw data into a labelled dataset with engineered features, ready for model training and evaluation.

---

## Pipeline

Run the scripts in the following order:

```bash
python scripts/dataset_building/filtering/get_showdown_hands.py
python scripts/dataset_building/showdown/player.py
python scripts/dataset_building/showdown/hand.py
python scripts/dataset_building/player_statistics/actions.py
python scripts/dataset_building/player_statistics/metrics.py
python scripts/labelling/emhs_labelling.py
python scripts/features/features.py
python scripts/labelling/equity_threshold_monte_carlo.py