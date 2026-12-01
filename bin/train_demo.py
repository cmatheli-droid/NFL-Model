
"""NFL MVP Ladder - training, evaluation and inference demo.

What this script does
---------------------
1. Downloads real NFL season stats (2010-2024) from nflverse.
2. Labels the AP MVP winner of each season (15 positives).
3. Trains a logistic regression that scores each offensive player-season.
4. Evaluates it by holding out one season at a time (leave-one-season-out).
5. Compares raw stats against position-adjusted stats to measure QB bias.
6. Can rank the players of any season, including a new one (inference).

Usage (run from the repository root)
------------------------------------
    python bin/train_demo.py                       # full demo
    python bin/train_demo.py --rank 2025           # rank 2025 with raw stats
    python bin/train_demo.py --rank 2025 --adjusted  # rank 2025, position-adjusted

Requires: pip install pandas numpy scikit-learn nflreadpy pyarrow
No API key is needed: this script only uses the free nflverse data.
"""
import argparse
import sys

import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Seasons used for training and testing.
FIRST_SEASON, LAST_SEASON = 2010, 2024

# AP MVP winners, one per season. These are the only positive labels.
MVP_WINNERS = {
    2010: "Tom Brady", 2011: "Aaron Rodgers", 2012: "Adrian Peterson",
    2013: "Peyton Manning", 2014: "Aaron Rodgers", 2015: "Cam Newton",
    2016: "Matt Ryan", 2017: "Tom Brady", 2018: "Patrick Mahomes",
    2019: "Lamar Jackson", 2020: "Aaron Rodgers", 2021: "Aaron Rodgers",
    2022: "Patrick Mahomes", 2023: "Lamar Jackson", 2024: "Josh Allen",
}

# The 11 statistics the model sees. Names and positions are NOT features,
# so the model is name-blind and position-blind.
FEATURES = [
    "PassingYards", "PassingTouchdowns", "PassingInterceptions",
    "PassingCompletionPercentage", "RushingYards", "RushingTouchdowns",
    "ReceivingYards", "ReceivingTouchdowns", "Touchdowns",
    "FumblesLost", "Played",
]

# Only offensive skill positions are scored (defense is not MVP-eligible in practice).
POSITIONS = ["QB", "RB", "FB", "WR", "TE"]


def _download(seasons):
    """Download regular-season player stats from nflverse.

    Args:
        seasons: list of int seasons, e.g. [2023, 2024].

    Returns:
        pandas.DataFrame of raw nflverse player-season rows.

    Raises:
        RuntimeError: if the download fails (no internet, or the season does
            not exist yet in nflverse).
        ValueError: if nflverse returns no rows for the seasons requested.
    """
    try:
        raw = nfl.load_player_stats(seasons, summary_level="reg").to_pandas()
    except Exception as err:  # network errors, missing season files, etc.
        raise RuntimeError(
            f"Could not download nflverse stats for {seasons}. "
            "Check your internet connection and that the season exists. "
            f"Original error: {err}"
        )
    if raw.empty:
        raise ValueError(f"nflverse returned no rows for seasons {seasons}.")
    return raw


def _features_from_raw(raw):
    """Turn raw nflverse rows into the model's feature table (no labels yet).

    Keeps only offensive skill positions and builds the 11 FEATURES. Touchdowns
    means rushing plus receiving TDs (passing TDs are counted separately).
    Completion percentage is recomputed as completions / attempts * 100.

    Args:
        raw: DataFrame from _download().

    Returns:
        DataFrame with Name, Position, Season and the 11 feature columns.
    """
    raw = raw[raw["position"].isin(POSITIONS)]
    return pd.DataFrame({
        "Name": raw["player_display_name"],
        "Position": raw["position"],
        "Season": raw["season"],
        "PassingYards": raw["passing_yards"],
        "PassingTouchdowns": raw["passing_tds"],
        "PassingInterceptions": raw["passing_interceptions"],
        # where() turns 0-attempt rows into NaN so we never divide by zero
        "PassingCompletionPercentage": (
            raw["completions"] / raw["attempts"].where(raw["attempts"] > 0) * 100
        ).fillna(0),
        "RushingYards": raw["rushing_yards"],
        "RushingTouchdowns": raw["rushing_tds"],
        "ReceivingYards": raw["receiving_yards"],
        "ReceivingTouchdowns": raw["receiving_tds"],
        "Touchdowns": raw["rushing_tds"] + raw["receiving_tds"],
        "FumblesLost": (raw["sack_fumbles_lost"] + raw["rushing_fumbles_lost"]
                        + raw["receiving_fumbles_lost"]),
        "Played": raw["games"],
    })


def load_training_data():
    """Build the labeled training table for 2010-2024.

    Each row is one offensive player-season with at least 8 games played.
    The MVP column is 1 for that season's AP MVP winner and 0 otherwise.

    Returns:
        DataFrame with Name, Position, Season, the 11 FEATURES and MVP.
    """
    df = _features_from_raw(_download(list(range(FIRST_SEASON, LAST_SEASON + 1))))
    # Label: 1 only when the player's name matches that season's winner
    df["MVP"] = [int(MVP_WINNERS.get(s) == n) for s, n in zip(df["Season"], df["Name"])]
    # Drop part-time players so tiny samples do not look elite
    return df[df["Played"] >= 8].reset_index(drop=True)


def load_season_stats(season, min_games=8):
    """Load one season's stats WITHOUT labels, for inference on a new season.

    Args:
        season: int, e.g. 2025.
        min_games: players with fewer games are dropped (default 8). Lower it
            (for example to 4) when ranking a season that is still in progress.

    Returns:
        DataFrame with Name, Position, Season and the 11 FEATURES.
    """
    df = _features_from_raw(_download([season]))
    df = df[df["Played"] >= min_games].reset_index(drop=True)
    if df.empty:
        raise ValueError(
            f"No players with at least {min_games} games in {season}. "
            "Try a smaller min_games."
        )
    return df


def add_position_adjusted(df):
    """Add position-adjusted copies of every feature (the bias test).

    Each stat is converted to a z-score within the same Season and Position,
    so a 1,200-yard receiver and a 4,000-yard passer are each compared with
    their own position. Zero-variance groups get a z-score of 0.

    Args:
        df: DataFrame with Season, Position and the 11 FEATURES.

    Returns:
        (adjusted_df, zcols): a copy with extra z_<feature> columns, and the
        list of those new column names.
    """
    adj = df.copy()
    zcols = []
    for f in FEATURES:
        grp = adj.groupby(["Season", "Position"])[f]
        std = grp.transform("std").replace(0, np.nan)  # avoid divide-by-zero
        adj["z_" + f] = ((adj[f] - grp.transform("mean")) / std).fillna(0)
        zcols.append("z_" + f)
    return adj, zcols


def make_model():
    """Build a fresh, untrained model.

    Scales every feature, then fits a logistic regression. class_weight is
    "balanced" because only 15 of about 5,600 rows are MVPs; without it the
    model would predict "not MVP" for everyone.

    Returns:
        sklearn Pipeline (StandardScaler -> LogisticRegression).
    """
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )


def evaluate(data, feats, label):
    """Leave-one-season-out evaluation.

    For each season: train on the other 14, score the held-out season, and
    record where the real MVP ranks. Also counts which positions fill the
    top-10 lists. Prints a short summary.

    Args:
        data: labeled DataFrame from load_training_data() (or its adjusted copy).
        feats: list of feature column names to use.
        label: text to print as the heading.
    """
    ranks, tops = [], []
    for season in range(FIRST_SEASON, LAST_SEASON + 1):
        train = data[data["Season"] != season]           # 14 seasons to learn from
        test = data[data["Season"] == season].copy()     # 1 unseen season
        model = make_model().fit(train[feats], train["MVP"])
        test["Score"] = model.predict_proba(test[feats])[:, 1]
        test["Rank"] = test["Score"].rank(ascending=False, method="first")
        ranks.append(int(test[test["MVP"] == 1].iloc[0]["Rank"]))
        tops.append(test.sort_values("Score", ascending=False).head(10))
    r = np.array(ranks)
    top10 = pd.concat(tops)
    print(f"\n{label}")
    print(f"  Real MVP ranked #1: {(r == 1).sum()}/{len(r)} | "
          f"top 3: {(r <= 3).sum()}/{len(r)} | top 5: {(r <= 5).sum()}/{len(r)}")
    print("  Position share of top-10 lists:",
          top10["Position"].value_counts(normalize=True).round(2).to_dict())


def mvp_ladder(data, feats, season, top_n=10):
    """Top-N ladder for a season that is in the training data.

    The model is trained on ALL labeled seasons, so this is a demo of the
    ladder, not a fair test (use evaluate() for honest accuracy).

    Args:
        data: labeled DataFrame.
        feats: feature columns to use.
        season: int season to rank.
        top_n: how many players to return.

    Returns:
        DataFrame with Rank, Name, Position, Score. Scores only rank players;
        they are not real probabilities.
    """
    model = make_model().fit(data[feats], data["MVP"])
    s = data[data["Season"] == season].copy()
    s["Score"] = model.predict_proba(s[feats])[:, 1]
    s = s.sort_values("Score", ascending=False).head(top_n)
    s.insert(0, "Rank", range(1, len(s) + 1))
    return s[["Rank", "Name", "Position", "Score"]]


def rank_new_season(season, top_n=10, adjusted=False, min_games=8):
    """Inference: rank a season the model has never seen.

    Trains on all labeled seasons (2010-2024), downloads the new season, and
    returns its top-N ladder.

    Args:
        season: int season to rank, e.g. 2025.
        top_n: number of players to return.
        adjusted: if True, use position-adjusted (z-score) features.
        min_games: minimum games played to be ranked.

    Returns:
        DataFrame with Rank, Name, Position, Score.
    """
    train = load_training_data()
    new = load_season_stats(season, min_games=min_games)
    feats = FEATURES
    if adjusted:
        train, feats = add_position_adjusted(train)   # z-scores are per season,
        new, _ = add_position_adjusted(new)           # so each table is adjusted on its own
    model = make_model().fit(train[feats], train["MVP"])
    new = new.copy()
    new["Score"] = model.predict_proba(new[feats])[:, 1]
    new = new.sort_values("Score", ascending=False).head(top_n)
    new.insert(0, "Rank", range(1, len(new) + 1))
    return new[["Rank", "Name", "Position", "Score"]]


def main(argv=None):
    """Command-line entry point (see the usage at the top of this file)."""
    parser = argparse.ArgumentParser(description="NFL MVP Ladder demo")
    parser.add_argument("--rank", type=int, metavar="SEASON",
                        help="rank the players of this season, e.g. 2025")
    parser.add_argument("--adjusted", action="store_true",
                        help="use position-adjusted features with --rank")
    parser.add_argument("--min-games", type=int, default=8,
                        help="minimum games played to be ranked (default 8)")
    args = parser.parse_args(argv)

    if args.rank is not None:
        kind = "position-adjusted" if args.adjusted else "raw stats"
        try:
            ladder = rank_new_season(args.rank, adjusted=args.adjusted,
                                     min_games=args.min_games)
        except (RuntimeError, ValueError) as err:
            # Show a short, readable message instead of a long traceback
            print(f"Error: {err}")
            sys.exit(1)
        print(f"{args.rank} MVP ladder ({kind}):")
        print(ladder.to_string(index=False))
        return

    # Default: the full demo
    data = load_training_data()
    print(f"Training rows: {len(data)} | MVP winners labeled: {data['MVP'].sum()}")

    adjusted, zfeatures = add_position_adjusted(data)
    evaluate(data, FEATURES, "Raw stats")
    evaluate(adjusted, zfeatures, "Position-adjusted stats")

    print(f"\n{LAST_SEASON} MVP ladder (raw stats):")
    print(mvp_ladder(data, FEATURES, LAST_SEASON).to_string(index=False))
    print(f"\n{LAST_SEASON} MVP ladder (position-adjusted stats):")
    print(mvp_ladder(adjusted, zfeatures, LAST_SEASON).to_string(index=False))


if __name__ == "__main__":
    main()
