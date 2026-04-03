# March Madness ML — CMU MMML Competition

Predicts NCAA Division I tournament outcomes for the CMU March Madness Machine Learning Competition.

## Tracks

We enter all four tracks, with **progressive brackets** being the primary target:

| Track | Strategy |
|-------|----------|
| Men's Progressive | Best chance — update predictions after each round using actual results |
| Women's Progressive | Same pipeline, less competition field |
| Men's Regular | Full bracket predicted before tournament starts |
| Women's Regular | Full bracket predicted before tournament starts |

Progressive brackets are favored because you can correct wrong predictions each round, dramatically reducing variance.

## Tiebreaker Predictions

| Championship | Predicted Finalists | Combined Score |
|---|---|---|
| Men's | Illinois vs Duke | **146** |
| Women's | Texas vs UCLA | **139** |

---

## Strategy

### 1. Feature Engineering (`features.py`)

For every team, we compute the following from the 2025–26 regular season:

**Basic Stats**
- Win percentage, points per game (PPG), points allowed per game (PAPG), scoring margin

**Shooting Efficiency**
- FG%, 3P%, FT%, 3-point attempt rate
- **Effective FG% (eFG%)** = (FGM + 0.5 × FGM3) / FGA — weights 3-pointers correctly

**Dean Oliver's Four Factors** (proven predictors of winning basketball)
1. **Effective FG%** — shooting efficiency
2. **Turnover rate** — possessions lost per possession
3. **Offensive rebounding rate** — second-chance opportunities
4. **Free throw rate** — FTM / FGA

**Defensive Metrics**
- Opponent FG%, opponent eFG% — measures how well a team limits quality shots

**Playmaking**
- Assists per game, turnovers per game, assist-to-turnover ratio
- Steals, blocks per game

**External Signals**
- **Tournament seed** (1–16) — encodes committee's overall team assessment
- **Massey average ranking** — composite of multiple ranking systems (available for men's)
- **Recent form** — win % over last 10 regular season games

For each matchup, features are built in three forms: `t1_*` (team 1 raw), `t2_*` (team 2 raw), and `diff_*` (team 1 minus team 2), giving the model both absolute quality and relative advantage signals.

### 2. Model (`model.py`)

- **Algorithm**: XGBoost gradient-boosted trees (falls back to sklearn GradientBoostingClassifier if XGBoost unavailable)
- **Training data**: Every NCAA tournament game from 2003–2025 (~23 seasons), with each game represented twice (both orderings) to balance the dataset
- **Hyperparameters**: 300 trees, depth 4, learning rate 0.05, 80% row/column subsampling
- **Validation**: 3-fold cross-validation, scored by ROC-AUC
- **Symmetry correction**: Final win probability averages predictions from both orderings (team A vs B and B vs A), eliminating any directional bias in features

### 3. Prediction Generation (`predict.py`)

Generates win/loss predictions for **all C(n, 2) head-to-head combinations** across every Division I team:
- Men's: 381 teams → **72,390 matchup predictions**
- Women's: 379 teams → **71,631 matchup predictions**

This exhaustive coverage lets the CMU bracket engine (`madness.py`) look up any possible game at any stage.

For **progressive mode**, any game already played is resolved using the known actual result rather than the model prediction, ensuring the bracket stays consistent with reality.

### 4. Score Prediction

Championship combined score is estimated by blending each team's offensive output against the opponent's defensive quality:

```
expected_score(team) = 0.75 × avg(team_ppg, opp_papg) + 0.25 × tournament_average
```

The 25% pull toward the tournament average accounts for the tighter defense and higher stakes of late-round games.

---

## Usage

### Setup
```bash
# Data is already included in data/MMML/data/
# Install dependencies:
pip install xgboost scikit-learn pandas numpy
```

### Train models
```bash
python model.py
```

### Generate predictions
```bash
python predict.py              # both genders
python predict.py --gender M   # men's only
python predict.py --retrain    # force retrain then predict
```

### Progressive bracket update (after each round)
```bash
# 1. Fill in actual results:
#    output/round1_M_results.csv  (columns: WTeamID, LTeamID)
#    output/round1_W_results.csv

# 2. Regenerate predictions incorporating known results:
python predict.py --progressive --round 1
```

### Visualize bracket
```bash
python predict.py --show_bracket
```

### Add 2026 seeds (if missing)
```bash
python add_seeds_2026.py --gender M
python add_seeds_2026.py --search "Duke"   # look up a team ID
```

---

## Output

Predictions are saved to `output/`:
- `MTourneyPredictions.csv` — Men's bracket (WTeamID, LTeamID)
- `WTourneyPredictions.csv` — Women's bracket (WTeamID, LTeamID)

Submit these files to the CMU MMML Google Form.

---

## Data Sources

All data from the CMU MMML package (`data/MMML/data/`), originally sourced from Kaggle's March Machine Learning Mania competition:

| File | Contents |
|------|----------|
| `MRegularSeasonDetailedResults.csv` | Men's regular season box scores (2003–2026) |
| `WRegularSeasonDetailedResults.csv` | Women's regular season box scores (2010–2026) |
| `MNCAATourneyCompactResults.csv` | Men's tournament results (2001–2025) |
| `WNCAATourneyCompactResults.csv` | Women's tournament results |
| `MNCAATourneySeeds.csv` | Men's tournament seeds (2002–2025) |
| `WNCAATourneySeeds.csv` | Women's tournament seeds |
| `MRankings.csv` | Massey composite rankings (men's only) |
| `MTeams.csv` / `WTeams.csv` | Team ID ↔ name mapping |
