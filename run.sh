#!/bin/bash
# One-stop setup and run script for March Madness predictions
# Run from the march-madness directory

set -e

echo "=== March Madness ML Competition ==="
echo ""

# Check for kaggle.json
if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
    echo "STEP 1: Set up Kaggle API key"
    echo "  1. Go to https://www.kaggle.com/settings"
    echo "  2. Scroll to API section, click 'Create New Token'"
    echo "  3. Download kaggle.json"
    echo "  4. Run:"
    echo "     mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/"
    echo "     chmod 600 ~/.kaggle/kaggle.json"
    echo ""
    echo "Then rerun this script."
    exit 1
fi

# Download data
if [ ! -d "data" ] || [ -z "$(ls data/ 2>/dev/null)" ]; then
    echo "STEP 1: Downloading data..."
    python download_data.py
else
    echo "STEP 1: Data already downloaded."
fi

echo ""
echo "STEP 2: Training models (this may take a few minutes)..."
python model.py

echo ""
echo "STEP 3: Generating initial predictions..."
python predict.py --gender both

echo ""
echo "Done! Predictions saved to output/"
echo "  output/MTourneyPredictions.csv  <- Men's bracket"
echo "  output/WTourneyPredictions.csv  <- Women's bracket"
echo ""
echo "Submit these files to: https://docs.google.com/forms/d/e/..."
echo ""
echo "=== Progressive Updates ==="
echo "After each round, fill in actual results and run:"
echo "  python progressive_update.py --round 1"
echo "  python progressive_update.py --round 2"
echo "  etc."
