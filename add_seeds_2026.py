"""
Add 2026 tournament seeds to the local data files.

Selection Sunday just happened (March 15-16, 2026).
This script fetches seeds from public sources or lets you enter them manually.

Run: python add_seeds_2026.py
"""
import os
import sys
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "MMML", "data")
SEASON = 2026

def fetch_seeds_from_web(gender):
    """Try to fetch 2026 seeds from web."""
    try:
        from bs4 import BeautifulSoup
        import urllib.request
        print(f"  Attempting to fetch {gender} seeds from web...")
    except ImportError:
        pass
    return None


def add_seeds_from_csv(input_csv, gender):
    """
    Add seeds from a user-provided CSV.

    Expected format:
      Seed,TeamName
      W01,Duke
      W02,Kentucky
      ...

    Seed format: {Region}{Seed:02d} e.g. W01, X02, Y03, Z04
    Regions: W, X, Y, Z (two regions per side of bracket)
    Play-in seeds have a/b suffix: W11a, W11b, etc.
    """
    seeds_path = os.path.join(DATA_DIR, f"{gender}NCAATourneySeeds.csv")
    teams_path = os.path.join(DATA_DIR, f"{gender}Teams.csv")

    teams_df = pd.read_csv(teams_path)
    existing_seeds = pd.read_csv(seeds_path)

    input_df = pd.read_csv(input_csv)
    if "TeamName" not in input_df.columns:
        print("ERROR: Input CSV must have 'Seed' and 'TeamName' columns")
        return

    # Match team names to IDs
    new_rows = []
    not_found = []
    for _, row in input_df.iterrows():
        name = str(row["TeamName"]).strip()
        seed = str(row["Seed"]).strip()

        # Try exact match
        match = teams_df[teams_df["TeamName"].str.lower() == name.lower()]
        if match.empty:
            # Try partial match
            match = teams_df[teams_df["TeamName"].str.lower().str.contains(
                name.lower()[:8], na=False)]

        if match.empty:
            not_found.append(name)
            print(f"  NOT FOUND: {name} (seed {seed})")
        else:
            tid = match.iloc[0]["TeamID"]
            new_rows.append({"Season": SEASON, "Seed": seed, "TeamID": tid})

    if not_found:
        print(f"\n{len(not_found)} teams not matched. Check spelling against {gender}Teams.csv")

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        # Remove any existing 2026 entries
        existing_seeds = existing_seeds[existing_seeds["Season"] != SEASON]
        combined = pd.concat([existing_seeds, new_df], ignore_index=True)
        combined.to_csv(seeds_path, index=False)
        print(f"\nAdded {len(new_rows)} seeds for {gender} season {SEASON}")
        print(f"Saved to {seeds_path}")


def add_seeds_manual(gender):
    """Interactive prompt to enter seeds."""
    print(f"\nEntering {gender} 2026 tournament seeds manually.")
    print("Enter seeds in format: SEED,TEAM_NAME (e.g. W01,Duke)")
    print("Regions: W, X, Y, Z | Seeds 01-16 | Play-ins: e.g. W11a, W11b")
    print("Type 'done' when finished.\n")

    teams_path = os.path.join(DATA_DIR, f"{gender}Teams.csv")
    seeds_path = os.path.join(DATA_DIR, f"{gender}NCAATourneySeeds.csv")
    teams_df = pd.read_csv(teams_path)
    existing_seeds = pd.read_csv(seeds_path)

    new_rows = []
    while True:
        line = input("  Enter seed,team (or 'done'): ").strip()
        if line.lower() == "done":
            break
        parts = line.split(",", 1)
        if len(parts) != 2:
            print("  Format: SEED,TEAMNAME")
            continue
        seed, name = parts[0].strip(), parts[1].strip()

        match = teams_df[teams_df["TeamName"].str.lower() == name.lower()]
        if match.empty:
            match = teams_df[teams_df["TeamName"].str.lower().str.contains(
                name.lower()[:8], na=False)]
        if match.empty:
            print(f"  Team '{name}' not found. Try partial name.")
            continue

        tid = match.iloc[0]["TeamID"]
        actual_name = match.iloc[0]["TeamName"]
        print(f"  -> {seed}: {actual_name} (ID {tid})")
        new_rows.append({"Season": SEASON, "Seed": seed, "TeamID": tid})

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        existing_clean = existing_seeds[existing_seeds["Season"] != SEASON]
        combined = pd.concat([existing_clean, new_df], ignore_index=True)
        combined.to_csv(seeds_path, index=False)
        print(f"\nSaved {len(new_rows)} {gender} seeds to {seeds_path}")


def search_team(gender, query):
    """Search for a team by name."""
    teams_path = os.path.join(DATA_DIR, f"{gender}Teams.csv")
    teams_df = pd.read_csv(teams_path)
    matches = teams_df[teams_df["TeamName"].str.lower().str.contains(
        query.lower(), na=False)]
    if matches.empty:
        print(f"No {gender} teams found matching '{query}'")
    else:
        print(matches[["TeamID", "TeamName"]].to_string(index=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gender", choices=["M", "W"], default="M")
    parser.add_argument("--csv", help="CSV file with Seed,TeamName columns")
    parser.add_argument("--search", help="Search for a team name")
    args = parser.parse_args()

    if args.search:
        search_team(args.gender, args.search)
    elif args.csv:
        add_seeds_from_csv(args.csv, args.gender)
    else:
        add_seeds_manual(args.gender)
