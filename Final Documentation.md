# NFL MVP Ladder

DTSC 3601 Data Science Studio 3, Group 5: Chelsea Mathelier, Sai Bevara, Opie Opie, Aishwarya Kompella

## Overview

The NFL MVP Ladder ranks offensive players (QB, RB, FB, WR, TE) as MVP candidates using season statistics only. The last non-QB MVP was Adrian Peterson in 2012, so we built a model to measure how much of the quarterback lean shows up in the stats themselves. The model never sees player names or positions. We also compare it with a position-adjusted version to quantify the lean.

## What the code does

`bin/train_demo.py`:

1. Downloads real nflverse stats for 2010-2024 (5,577 player-seasons with at least 8 games played).
2. Labels the 15 AP MVP winners.
3. Trains a logistic regression on 11 stats.
4. Evaluates it by holding out one season at a time (leave-one-season-out).
5. Repeats the evaluation with position-adjusted z-scores to measure QB bias.
6. Prints MVP ladders, and can rank a new season it has never seen.

`intial_demo.ipynb` shows the data-ingestion step: weekly SportsDataIO stats saved to AWS S3.

## Architecture and where it runs

- **Data:** pulled from two APIs. SportsDataIO weekly stats are saved to AWS S3 (`raw/` and `processed/`) by the notebook. nflverse season stats (2010-2024) are downloaded directly by `train_demo.py`. No data is uploaded from a local machine.
- **Training and inference:** run in a Jupyter notebook on Amazon SageMaker.
- **Next step:** read the training data from
