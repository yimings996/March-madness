"""
Write 2026 tournament seeds to the local data files.
Run this script once to populate MNCAATourneySeeds.csv for 2026.
"""
import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "MMML", "data")

# ─── 2026 MEN'S BRACKET ──────────────────────────────────────────────────────
# Region letters: W=East, X=West, Y=Midwest, Z=South
# Play-in (First Four) seeds have 'a'/'b' suffix
MENS_SEEDS = [
    # EAST (W)
    ("W01", "Duke"),
    ("W02", "Connecticut"),
    ("W03", "Michigan St"),
    ("W04", "Kansas"),
    ("W05", "St John's"),
    ("W06", "Louisville"),
    ("W07", "UCLA"),
    ("W08", "Ohio St"),
    ("W09", "TCU"),
    ("W10", "UCF"),
    ("W11", "South Florida"),   # play-in teams — mark as W11a/W11b if needed
    ("W12", "Northern Iowa"),
    ("W13", "Cal Baptist"),
    ("W14", "N Dakota St"),
    ("W15", "Furman"),
    ("W16", "Siena"),

    # WEST (X)
    ("X01", "Arizona"),
    ("X02", "Purdue"),
    ("X03", "Gonzaga"),
    ("X04", "Arkansas"),
    ("X05", "Wisconsin"),
    ("X06", "BYU"),
    ("X07", "Villanova"),
    ("X08", "Utah St"),
    ("X09", "Miami FL"),
    ("X10", "Missouri"),
    ("X11a", "Texas"),           # First Four play-in
    ("X11b", "NC State"),        # First Four play-in
    ("X12", "High Point"),
    ("X13", "Hawaii"),
    ("X14", "Kennesaw St"),
    ("X15", "Queens"),
    ("X16", "LIU Brooklyn"),

    # MIDWEST (Y)
    ("Y01", "Michigan"),
    ("Y02", "Iowa St"),
    ("Y03", "Virginia"),
    ("Y04", "Alabama"),
    ("Y05", "Texas Tech"),
    ("Y06", "Tennessee"),
    ("Y07", "Kentucky"),
    ("Y08", "Georgia"),
    ("Y09", "St Louis"),
    ("Y10", "SMU"),
    ("Y11", "Miami OH"),
    ("Y12", "Akron"),
    ("Y13", "Wright St"),
    ("Y14", "Hofstra"),
    ("Y15", "UMBC"),
    ("Y16a", "Howard"),          # First Four play-in
    ("Y16b", "Prairie View"),    # First Four play-in

    # SOUTH (Z)
    ("Z01", "Florida"),
    ("Z02", "Houston"),
    ("Z03", "Illinois"),
    ("Z04", "Nebraska"),
    ("Z05", "Vanderbilt"),
    ("Z06", "North Carolina"),
    ("Z07", "St Mary's CA"),
    ("Z08", "Clemson"),
    ("Z09", "Iowa"),
    ("Z10", "Texas A&M"),
    ("Z11", "VCU"),
    ("Z12", "McNeese St"),
    ("Z13", "Troy"),
    ("Z14", "Penn"),
    ("Z15", "Idaho"),
    ("Z16a", "Lehigh"),          # First Four play-in
    ("Z16b", "Prairie View"),    # First Four play-in (adjust if wrong)
]

# ─── 2026 WOMEN'S BRACKET ────────────────────────────────────────────────────
# 1-seeds: UConn, UCLA, Texas, South Carolina
WOMENS_SEEDS = [
    # ALBANY REGION (W) — placeholder region names
    ("W01", "Connecticut"),
    ("W02", "Notre Dame"),
    ("W03", "LSU"),
    ("W04", "Oklahoma"),
    ("W05", "Duke"),
    ("W06", "Ohio St"),
    ("W07", "Kansas St"),
    ("W08", "Nebraska"),
    ("W09", "Florida"),
    ("W10", "Mississippi"),
    ("W11", "Northwestern"),
    ("W12", "DePaul"),
    ("W13", "Green Bay"),
    ("W14", "Norfolk St"),
    ("W15", "Lipscomb"),
    ("W16", "Maine"),

    # PORTLAND REGION (X)
    ("X01", "UCLA"),
    ("X02", "Michigan"),
    ("X03", "Baylor"),
    ("X04", "NC State"),
    ("X05", "Maryland"),
    ("X06", "Virginia Tech"),
    ("X07", "Iowa St"),
    ("X08", "Missouri"),
    ("X09", "Iowa"),
    ("X10", "Colorado"),
    ("X11", "Georgia"),
    ("X12", "North Carolina"),
    ("X13", "Gonzaga"),
    ("X14", "Morehead St"),
    ("X15", "Sacred Heart"),
    ("X16", "Alabama St"),

    # SPOKANE REGION (Y)
    ("Y01", "Texas"),
    ("Y02", "Stanford"),
    ("Y03", "Tennessee"),
    ("Y04", "Indiana"),
    ("Y05", "Utah"),
    ("Y06", "Arkansas"),
    ("Y07", "Kentucky"),
    ("Y08", "Virginia"),
    ("Y09", "Wisconsin"),
    ("Y10", "Marquette"),
    ("Y11", "Alabama"),
    ("Y12", "James Madison"),
    ("Y13", "Chattanooga"),
    ("Y14", "FGCU"),
    ("Y15", "Mercer"),
    ("Y16", "UNC Asheville"),

    # BRIDGEPORT REGION (Z)
    ("Z01", "South Carolina"),
    ("Z02", "Texas A&M"),
    ("Z03", "West Virginia"),
    ("Z04", "Louisville"),
    ("Z05", "Michigan St"),
    ("Z06", "TCU"),
    ("Z07", "Penn St"),
    ("Z08", "Oregon"),
    ("Z09", "Rutgers"),
    ("Z10", "Syracuse"),
    ("Z11", "Clemson"),
    ("Z12", "Belmont"),
    ("Z13", "SE Missouri St"),
    ("Z14", "Vermont"),
    ("Z15", "Jackson St"),
    ("Z16", "CS Fullerton"),
]


def fuzzy_match(name, teams_df):
    """Try to match a team name to an ID."""
    name_lower = name.lower().strip()
    # Exact
    m = teams_df[teams_df["TeamName"].str.lower() == name_lower]
    if not m.empty:
        return m.iloc[0]["TeamID"], m.iloc[0]["TeamName"]
    # Starts with
    m = teams_df[teams_df["TeamName"].str.lower().str.startswith(name_lower[:6])]
    if len(m) == 1:
        return m.iloc[0]["TeamID"], m.iloc[0]["TeamName"]
    # Contains
    m = teams_df[teams_df["TeamName"].str.lower().str.contains(name_lower[:8], na=False)]
    if len(m) == 1:
        return m.iloc[0]["TeamID"], m.iloc[0]["TeamName"]
    return None, None


def write_seeds(gender, seed_list):
    teams_path = os.path.join(DATA_DIR, f"{gender}Teams.csv")
    seeds_path = os.path.join(DATA_DIR, f"{gender}NCAATourneySeeds.csv")

    teams_df = pd.read_csv(teams_path)
    existing = pd.read_csv(seeds_path)

    new_rows = []
    not_found = []

    for seed, name in seed_list:
        tid, matched_name = fuzzy_match(name, teams_df)
        if tid is None:
            not_found.append((seed, name))
        else:
            new_rows.append({"Season": 2026, "Seed": seed, "TeamID": int(tid)})

    print(f"\n{gender}: matched {len(new_rows)}/{len(seed_list)} teams")
    if not_found:
        print(f"  NOT FOUND ({len(not_found)}):")
        for s, n in not_found:
            print(f"    {s}: '{n}'")
        print(f"\n  Run: python add_seeds_2026.py --search <partial_name> --gender {gender}")
        print(f"  to find correct names, then fix MENS_SEEDS/WOMENS_SEEDS in this file.")

    if new_rows:
        clean = existing[existing["Season"] != 2026]
        combined = pd.concat([clean, pd.DataFrame(new_rows)], ignore_index=True)
        combined.to_csv(seeds_path, index=False)
        print(f"  Saved {len(new_rows)} seeds to {seeds_path}")

    return not_found


if __name__ == "__main__":
    print("Writing 2026 Men's seeds...")
    unmatched_m = write_seeds("M", MENS_SEEDS)

    print("\nWriting 2026 Women's seeds...")
    unmatched_w = write_seeds("W", WOMENS_SEEDS)

    print("\n--- Summary ---")
    total_unmatched = len(unmatched_m) + len(unmatched_w)
    if total_unmatched == 0:
        print("All teams matched! Run: python predict.py")
    else:
        print(f"{total_unmatched} teams unmatched. Fix names in seed_2026.py and rerun.")
