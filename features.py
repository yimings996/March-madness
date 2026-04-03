"""
Feature engineering for March Madness predictions.
Uses CMU MMML local data (data/MMML/data/).
"""
import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "MMML", "data")


def load_csv(name):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing: {path}")
    return pd.read_csv(path)


def build_team_season_stats(gender="M", season=2026):
    """
    Compute per-team statistics from detailed regular season results.
    Returns DataFrame indexed by TeamID.
    """
    prefix = gender
    detailed = load_csv(f"{prefix}RegularSeasonDetailedResults.csv")
    season_data = detailed[detailed["Season"] == season].copy()

    if len(season_data) == 0:
        # Fallback to most recent available season
        available = sorted(detailed["Season"].unique())
        season = available[-1]
        print(f"  Warning: No {gender} data for requested season, using {season}")
        season_data = detailed[detailed["Season"] == season].copy()

    teams = set(season_data["WTeamID"]) | set(season_data["LTeamID"])
    records = []

    for tid in teams:
        wins = season_data[season_data["WTeamID"] == tid]
        losses = season_data[season_data["LTeamID"] == tid]

        n_wins = len(wins)
        n_losses = len(losses)
        n_games = n_wins + n_losses
        if n_games == 0:
            continue

        # Basic stats
        pts_for = wins["WScore"].sum() + losses["LScore"].sum()
        pts_against = wins["LScore"].sum() + losses["WScore"].sum()

        def stat_sum(w_col, l_col):
            return wins[w_col].sum() + losses[l_col].sum()

        fgm = stat_sum("WFGM", "LFGM")
        fga = stat_sum("WFGA", "LFGA")
        fgm3 = stat_sum("WFGM3", "LFGM3")
        fga3 = stat_sum("WFGA3", "LFGA3")
        ftm = stat_sum("WFTM", "LFTM")
        fta = stat_sum("WFTA", "LFTA")
        reb_off = stat_sum("WOR", "LOR")
        reb_def = stat_sum("WDR", "LDR")
        ast = stat_sum("WAst", "LAst")
        to = stat_sum("WTO", "LTO")
        stl = stat_sum("WStl", "LStl")
        blk = stat_sum("WBlk", "LBlk")

        # Opponent stats
        opp_fgm = stat_sum("LFGM", "WFGM")
        opp_fga = stat_sum("LFGA", "WFGA")
        opp_fgm3 = stat_sum("LFGM3", "WFGM3")
        opp_fga3 = stat_sum("LFGA3", "WFGA3")
        opp_reb_off = stat_sum("LOR", "WOR")

        # Four factors (Dean Oliver)
        # Effective FG%
        efg = (fgm + 0.5 * fgm3) / max(fga, 1)
        opp_efg = (opp_fgm + 0.5 * opp_fgm3) / max(opp_fga, 1)
        # Turnover rate
        poss_approx = fga - reb_off + to + 0.44 * fta
        to_rate = to / max(poss_approx, 1)
        # Offensive rebounding rate
        orb_rate = reb_off / max(reb_off + opp_reb_off + reb_def - opp_reb_off, 1)
        # FT rate
        ft_rate = ftm / max(fga, 1)

        feat = {
            "TeamID": tid,
            "win_pct": n_wins / n_games,
            "n_wins": n_wins,
            "n_games": n_games,
            "ppg": pts_for / n_games,
            "papg": pts_against / n_games,
            "margin": (pts_for - pts_against) / n_games,
            "fg_pct": fgm / max(fga, 1),
            "fg3_pct": fgm3 / max(fga3, 1),
            "fg3_rate": fga3 / max(fga, 1),
            "ft_pct": ftm / max(fta, 1),
            "efg": efg,
            "opp_efg": opp_efg,
            "to_rate": to_rate,
            "orb_rate": orb_rate,
            "ft_rate": ft_rate,
            "reb_pg": (reb_off + reb_def) / n_games,
            "ast_pg": ast / n_games,
            "to_pg": to / n_games,
            "stl_pg": stl / n_games,
            "blk_pg": blk / n_games,
            "ast_to": ast / max(to, 1),
            "opp_fg_pct": opp_fgm / max(opp_fga, 1),
        }
        records.append(feat)

    df = pd.DataFrame(records).set_index("TeamID")

    # Recent form: last 10 games
    season_data_sorted = season_data.sort_values("DayNum")
    for tid in df.index:
        recent = season_data_sorted[
            (season_data_sorted["WTeamID"] == tid) |
            (season_data_sorted["LTeamID"] == tid)
        ].tail(10)
        recent_wins = (recent["WTeamID"] == tid).sum()
        df.loc[tid, "recent_win_pct"] = recent_wins / max(len(recent), 1)

    return df


def add_seeds(team_stats, gender="M", season=2026):
    """Add tournament seed. Returns 16 (worst) if team not seeded."""
    prefix = gender
    seeds = load_csv(f"{prefix}NCAATourneySeeds.csv")
    season_seeds = seeds[seeds["Season"] == season]

    def parse_seed(s):
        digits = ''.join(c for c in str(s) if c.isdigit())
        return int(digits) if digits else 16

    if len(season_seeds) == 0:
        print(f"  Warning: No {gender} tournament seeds found for {season}.")
        team_stats["seed"] = 16
        team_stats["in_tournament"] = False
        return team_stats

    season_seeds = season_seeds.copy()
    season_seeds["seed_num"] = season_seeds["Seed"].apply(parse_seed)
    # Drop duplicate TeamIDs (play-in teams can appear twice); keep lowest seed number
    season_seeds = season_seeds.sort_values("seed_num").drop_duplicates(subset="TeamID", keep="first")
    seed_map = season_seeds.set_index("TeamID")["seed_num"]

    team_stats["seed"] = team_stats.index.map(seed_map).fillna(16)
    team_stats["in_tournament"] = team_stats.index.isin(season_seeds["TeamID"])
    return team_stats


def add_rankings(team_stats, gender="M", season=2026):
    """Add average ranking from MRankings.csv (CMU format)."""
    prefix = gender
    rankings_file = f"{prefix}Rankings.csv"
    try:
        rankings = load_csv(rankings_file)
    except FileNotFoundError:
        return team_stats

    if "AveRank" not in rankings.columns:
        return team_stats

    season_rankings = rankings[rankings["Season"] == season]
    if len(season_rankings) == 0:
        return team_stats

    last_day = season_rankings["RankingDayNum"].max()
    final_rankings = season_rankings[season_rankings["RankingDayNum"] == last_day]

    avg_rank = final_rankings.set_index("TeamID")["AveRank"]
    team_stats["avg_rank"] = team_stats.index.map(avg_rank).fillna(300)
    return team_stats


def get_tourney_teams(gender="M", season=2026):
    """Return sorted list of TeamIDs in the tournament for given season."""
    prefix = gender
    seeds = load_csv(f"{prefix}NCAATourneySeeds.csv")
    season_seeds = seeds[seeds["Season"] == season]
    if len(season_seeds) == 0:
        return []
    return sorted(season_seeds["TeamID"].unique().tolist())


def build_matchup_features(team_stats, team1_id, team2_id):
    """
    Build feature vector for a head-to-head matchup.
    diff_* = team1 - team2 (positive favors team1).
    """
    if team1_id not in team_stats.index or team2_id not in team_stats.index:
        return None

    t1 = team_stats.loc[team1_id]
    t2 = team_stats.loc[team2_id]

    feat = {}
    for col in team_stats.columns:
        v1, v2 = t1[col], t2[col]
        feat[f"t1_{col}"] = float(v1)
        feat[f"t2_{col}"] = float(v2)
        try:
            # For seed/rank: lower is better, invert diff so positive = team1 advantage
            if col in ("seed", "avg_rank"):
                feat[f"diff_{col}"] = float(v2) - float(v1)
            else:
                feat[f"diff_{col}"] = float(v1) - float(v2)
        except (TypeError, ValueError):
            feat[f"diff_{col}"] = 0.0

    return feat


def build_training_data(gender="M"):
    """
    Build historical matchup training data from past tournament results.
    Returns (X DataFrame, y Series).
    """
    prefix = gender
    tourney = load_csv(f"{prefix}NCAATourneyCompactResults.csv")
    seasons = sorted(s for s in tourney["Season"].unique() if s >= 2003)

    X_rows, y_rows = [], []

    for season in seasons:
        print(f"  Processing {gender} season {season}...")
        try:
            team_stats = build_team_season_stats(gender, season)
            team_stats = add_seeds(team_stats, gender, season)
            team_stats = add_rankings(team_stats, gender, season)
        except Exception as e:
            print(f"    Skipping {season}: {e}")
            continue

        season_games = tourney[tourney["Season"] == season]
        for _, row in season_games.iterrows():
            wid, lid = row["WTeamID"], row["LTeamID"]
            for t1, t2, label in [(wid, lid, 1), (lid, wid, 0)]:
                feat = build_matchup_features(team_stats, t1, t2)
                if feat is not None:
                    X_rows.append(feat)
                    y_rows.append(label)

    return pd.DataFrame(X_rows), pd.Series(y_rows)
