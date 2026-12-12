#!/bin/bash
# One-click launcher for macOS. Keeps dependencies inside this project.
set -e
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Creating project environment..."
  python3 -m venv .venv
fi
source .venv/bin/activate

# Install dependencies only when the environment does not already have the essentials.
if ! python -c "import streamlit, pandas, sklearn, joblib, matplotlib, pytest" >/dev/null 2>&1; then
  echo "Installing required packages (internet connection required for first setup)..."
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
fi

# Rebuild model files using this environment's scikit-learn version to avoid pickle/version mismatch.
echo "Refreshing model files for this Python environment..."
python train_model.py

echo "Running project tests..."
python -m pytest -q

echo "Starting Streamlit dashboard..."
streamlit run app.py
