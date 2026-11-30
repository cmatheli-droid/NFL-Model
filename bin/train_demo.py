
"""NFL MVP Ladder - training demo.

Loads real NFL season stats (2010-2024) from nflverse, labels MVP winners,
tests a model by holding out one season at a time, and prints an MVP ladder.
Compares raw stats against position-adjusted stats to show QB bias.

Run from the repository root:  python bin/train_demo.py
Requires: pip install pandas scikit-learn numpy nflreadpy pyarrow
"""
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FIRST_SEASON, LAST_SEASON = 2010, 2024

MVP_WINNERS = {
    2010: "Tom Brady", 2011: "Aaron Rodgers", 2012: "Adrian Peterson",
    2013: "Peyton Manning", 2014: "Aaron Rodgers", 2015: "Cam Newton",
    2016: "Matt Ryan", 2017: "Tom Brady", 2018: "Patrick Mahomes",
    2019: "Lamar Jackson", 2020: "Aaron Rodgers", 2021: "Aaron Rodgers",
    2022: "Patrick Mahomes", 2023: "Lamar Jackson", 2024: "Josh Allen",
}

FEATURES = [
    "PassingYards", "PassingTouchdowns", "PassingInterceptions",
    "PassingCompletionPercentage", "RushingYards", "RushingTouchdowns",
    "ReceivingYards", "ReceivingTouchdowns", "Touchdowns",
    "FumblesLost", "Played",
]


def load_training_data():
    raw = nfl.load_player_stats(
        list(range(FIRST_SEASON, LAST_SEASON + 1)), summary_level="reg"
    ).to_pandas()
    raw = raw[raw["position"].isin(["QB", "RB", "FB", "WR", "TE"])]

    df = pd.DataFrame({
        "Name": raw["player_display_name"],
        "Position": raw["position"],
        "Season": raw["season"],
        "PassingYards": raw["passing_yards"],
        "PassingTouchdowns": raw["passing_tds"],
        "PassingInterceptions": raw["passing_interceptions"],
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
    df["MVP"] = [int(MVP_WINNERS.get(s) == n) for s, n in zip(df["Season"], df["Name"])]
    return df[df["Played"] >= 8].reset_index(drop=True)


def add_position_adjusted(df):
    """Add z-scores of each stat within the same position and season."""
    adj = df.copy()
    zcols = []
    for f in FEATURES:
        grp = adj.groupby(["Season", "Position"])[f]
        std = grp.transform("std").replace(0, np.nan)
        adj["z_" + f] = ((adj[f] - grp.transform("mean")) / std).fillna(0)
        zcols.append("z_" + f)
    return adj, zcols


def make_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )


def evaluate(data, feats, label):
    """Hold out each season, train on the rest, rank that season's players."""
    ranks, tops = [], []
    for season in range(FIRST_SEASON, LAST_SEASON + 1):
        train = data[data["Season"] != season]
        test = data[data["Season"] == season].copy()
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
    model = make_model().fit(data[feats], data["MVP"])
    s = data[data["Season"] == season].copy()
    s["Score"] = model.predict_proba(s[feats])[:, 1]
    s = s.sort_values("Score", ascending=False).head(top_n)
    s.insert(0, "Rank", range(1, len(s) + 1))
    return s[["Rank", "Name", "Position", "Score"]]


if __name__ == "__main__":
    data = load_training_data()
    print(f"Training rows: {len(data)} | MVP winners labeled: {data['MVP'].sum()}")

    adjusted, zfeatures = add_position_adjusted(data)
    evaluate(data, FEATURES, "Raw stats")
    evaluate(adjusted, zfeatures, "Position-adjusted stats")

    print(f"\n{LAST_SEASON} MVP ladder (raw stats):")
    print(mvp_ladder(data, FEATURES, LAST_SEASON).to_string(index=False))
    print(f"\n{LAST_SEASON} MVP ladder (position-adjusted stats):")
    print(mvp_ladder(adjusted, zfeatures, LAST_SEASON).to_string(index=False))