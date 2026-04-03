"""
Progressive bracket updater.

After each round of the tournament, run this script with the actual game results
to regenerate your predictions, leveraging known winners.

Usage:
  python progressive_update.py --round 1
  python progressive_update.py --round 2 --results_csv output/round1_results.csv

You manually fill in output/round{N}_results.csv as games complete:
  WTeamID,LTeamID
  1234,5678
  ...
"""
import os
import sys
import argparse
import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(__file__), "output")


def create_results_template(round_num, gender):
    """Create a template CSV for entering round results."""
    template_path = os.path.join(OUT_DIR, f"round{round_num}_{gender}_results.csv")
    if not os.path.exists(template_path):
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(template_path, "w") as f:
            f.write("WTeamID,LTeamID\n")
            f.write("# Fill in actual game results below\n")
            f.write("# Example: 1234,5678  (team 1234 beat team 5678)\n")
        print(f"Created results template: {template_path}")
        print("Fill in actual game results, then rerun this script.")
    return template_path


def combine_known_results(round_num, gender):
    """Combine all known results up through round_num."""
    all_rows = []
    for r in range(1, round_num + 1):
        path = os.path.join(OUT_DIR, f"round{r}_{gender}_results.csv")
        if os.path.exists(path):
            try:
                df = pd.read_csv(path, comment="#")
                df = df.dropna()
                df["WTeamID"] = df["WTeamID"].astype(int)
                df["LTeamID"] = df["LTeamID"].astype(int)
                all_rows.append(df)
                print(f"  Loaded round {r}: {len(df)} results")
            except Exception as e:
                print(f"  Warning: Could not parse round {r} results: {e}")

    if not all_rows:
        return None

    combined = pd.concat(all_rows, ignore_index=True)
    combined_path = os.path.join(OUT_DIR, f"combined_{gender}_results.csv")
    combined.to_csv(combined_path, index=False)
    return combined_path


def main():
    parser = argparse.ArgumentParser(description="Progressive bracket update")
    parser.add_argument("--round", type=int, required=True,
                        help="Current round number (1=first round, 2=second, etc)")
    parser.add_argument("--gender", choices=["M", "W", "both"], default="both")
    args = parser.parse_args()

    genders = ["M", "W"] if args.gender == "both" else [args.gender]

    for gender in genders:
        print(f"\n=== Processing {gender} progressive update (after round {args.round}) ===")

        # Create template for next round if needed
        create_results_template(args.round, gender)

        # Check if current round results exist and are filled in
        results_path = os.path.join(OUT_DIR, f"round{args.round}_{gender}_results.csv")
        try:
            df = pd.read_csv(results_path, comment="#")
            df = df.dropna()
            if len(df) == 0:
                print(f"  No results entered yet for round {args.round}.")
                print(f"  Fill in: {results_path}")
                continue
        except Exception:
            print(f"  Results file not ready: {results_path}")
            continue

        # Combine all known results
        combined_path = combine_known_results(args.round, gender)

        # Generate new predictions
        from predict import run_gender
        run_gender(gender, progressive=True, known_results_path=combined_path)

        print(f"\n  Updated {gender} predictions saved to output/{'M' if gender == 'M' else 'W'}TourneyPredictions.csv")
        print("  Submit this file to the CMU MMML competition!")


if __name__ == "__main__":
    main()
