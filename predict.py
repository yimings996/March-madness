"""
Generate March Madness bracket predictions for CMU MMML competition.

Output: output/{M|W}NCAATourneyPredictions.csv with columns WTeamID, LTeamID
This covers all possible head-to-head matchups so the bracket engine can
look up any game.

Usage:
  python predict.py                          # predict all, both genders
  python predict.py --gender M               # men's only
  python predict.py --gender W               # women's only
  python predict.py --season 2026            # specific season
  python predict.py --show_bracket           # print bracket view

Progressive (after each round):
  python predict.py --progressive --round 1
"""
import os
import sys
import argparse
import itertools
import pandas as pd

# Add MMML dir to path for using CMU's bracket code
MMML_DIR = os.path.join(os.path.dirname(__file__), "data", "MMML")
sys.path.insert(0, MMML_DIR)

from features import (
    build_team_season_stats, add_seeds, add_rankings,
    get_tourney_teams, load_csv, DATA_DIR
)
from model import load_model, predict_matchup_prob, train

OUT_DIR = os.path.join(os.path.dirname(__file__), "output")
DEFAULT_SEASON = 2026


def ensure_model(gender):
    model_dir = os.path.join(os.path.dirname(__file__), "models")
    if not os.path.exists(os.path.join(model_dir, f"{gender}_model.pkl")):
        print(f"No {gender} model found. Training...")
        train(gender)
    return load_model(gender)


def build_stats(gender, season):
    print(f"  Building {gender} team stats for season {season}...")
    stats = build_team_season_stats(gender, season)
    stats = add_seeds(stats, gender, season)
    stats = add_rankings(stats, gender, season)
    return stats


def predict_all_pairs(gender, team_stats, clf, feature_cols,
                      tourney_teams, known_winners=None):
    """
    Generate winner prediction for every possible pair of tourney teams.
    Returns DataFrame with columns WTeamID, LTeamID.
    """
    print(f"  Generating predictions for {len(tourney_teams)} teams "
          f"({len(tourney_teams)*(len(tourney_teams)-1)//2} matchups)...")

    rows = []
    for t1, t2 in itertools.combinations(tourney_teams, 2):
        if known_winners and (t1, t2) in known_winners:
            winner, loser = t1, t2
        elif known_winners and (t2, t1) in known_winners:
            winner, loser = t2, t1
        else:
            p = predict_matchup_prob(clf, feature_cols, team_stats, t1, t2)
            winner, loser = (t1, t2) if p >= 0.5 else (t2, t1)
        rows.append({"WTeamID": winner, "LTeamID": loser})

    return pd.DataFrame(rows)


def load_known_results(path):
    df = pd.read_csv(path, comment="#").dropna()
    df["WTeamID"] = df["WTeamID"].astype(int)
    df["LTeamID"] = df["LTeamID"].astype(int)
    return {(r["WTeamID"], r["LTeamID"]) for _, r in df.iterrows()}


def show_bracket(gender, season, predictions_path):
    """Use CMU's bracket visualization."""
    try:
        from madness import Bracket
        b = Bracket(season, gender)
        b.seed()
        b.fill()
        print(f"\n{'='*60}")
        print(f"{'Men' if gender == 'M' else 'Women'}'s Bracket Prediction")
        print('='*60)
        b.show()
        b.score()
    except Exception as e:
        print(f"Could not show bracket: {e}")


def run_gender(gender, season=DEFAULT_SEASON, progressive=False,
               round_num=None, show=False):
    print(f"\n{'='*55}")
    print(f"{'Men' if gender == 'M' else 'Women'}'s predictions (season {season})")
    print('='*55)

    clf, feature_cols = ensure_model(gender)
    team_stats = build_stats(gender, season)

    # Use ALL teams in the teams file (submission requires all C(n,2) combinations)
    all_teams_df = load_csv(f"{gender}Teams.csv")
    all_teams = sorted(all_teams_df["TeamID"].tolist())
    print(f"  Using all {len(all_teams)} D1 teams ({len(all_teams)*(len(all_teams)-1)//2} matchups)")

    # Progressive: load known results up to current round
    known_winners = None
    if progressive and round_num:
        results_paths = [
            os.path.join(OUT_DIR, f"round{r}_{gender}_results.csv")
            for r in range(1, round_num + 1)
        ]
        all_known = set()
        for p in results_paths:
            if os.path.exists(p):
                all_known |= load_known_results(p)
        if all_known:
            print(f"  Using {len(all_known)} known results")
            known_winners = all_known

    predictions = predict_all_pairs(
        gender, team_stats, clf, feature_cols, all_teams, known_winners
    )

    # Save output
    os.makedirs(OUT_DIR, exist_ok=True)
    out_name = f"{'M' if gender == 'M' else 'W'}NCAATourneyPredictions.csv"
    out_path = os.path.join(OUT_DIR, out_name)
    predictions.to_csv(out_path, index=False)
    print(f"  Saved {len(predictions)} matchup predictions to {out_path}")

    # Show top picks with names
    print("\n  Sample picks:")
    try:
        teams_df = load_csv(f"{gender}Teams.csv").set_index("TeamID")
        seed_info = load_csv(f"{gender}NCAATourneySeeds.csv")
        seed_info = seed_info[seed_info["Season"] == season]
        seed_map = seed_info.set_index("TeamID")["Seed"].to_dict()

        # Show first round matchups (seeds 1-16, 2-15, etc.)
        shown = 0
        for _, row in predictions.iterrows():
            wid, lid = int(row["WTeamID"]), int(row["LTeamID"])
            wseed = seed_map.get(wid, "??")
            lseed = seed_map.get(lid, "??")
            wname = teams_df.loc[wid, "TeamName"] if wid in teams_df.index else str(wid)
            lname = teams_df.loc[lid, "TeamName"] if lid in teams_df.index else str(lid)
            print(f"    ({wseed}) {wname:<25} beats  ({lseed}) {lname}")
            shown += 1
            if shown >= 15:
                break
    except Exception:
        for _, row in predictions.head(10).iterrows():
            print(f"    {int(row['WTeamID'])} beats {int(row['LTeamID'])}")

    if show:
        # Copy predictions to MMML data dir for bracket display
        import shutil
        bracket_path = os.path.join(DATA_DIR, f"{gender}NCAATourneyPredictions.csv")
        shutil.copy(out_path, bracket_path)
        show_bracket(gender, season, out_path)

    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gender", choices=["M", "W", "both"], default="both")
    parser.add_argument("--season", type=int, default=DEFAULT_SEASON)
    parser.add_argument("--progressive", action="store_true")
    parser.add_argument("--round", type=int, dest="round_num", default=None)
    parser.add_argument("--show_bracket", action="store_true")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    if args.retrain:
        genders = ["M", "W"] if args.gender == "both" else [args.gender]
        for g in genders:
            train(g)

    genders = ["M", "W"] if args.gender == "both" else [args.gender]
    for g in genders:
        try:
            run_gender(g, args.season, args.progressive,
                      args.round_num, args.show_bracket)
        except Exception as e:
            print(f"ERROR ({g}): {e}")
            import traceback; traceback.print_exc()

    print(f"\nDone. Output in: {OUT_DIR}/")
    print("Submit MTourneyPredictions.csv and WTourneyPredictions.csv")


if __name__ == "__main__":
    main()
