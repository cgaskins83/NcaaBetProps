#!/usr/bin/env bash
# Render startup script
# Strategy: start Streamlit immediately so Render's health check passes,
# then seed + train in the background on first run.
# On subsequent deploys: run daily update (fast) then start.

set -e

DB="ncaa_wbk_props.db"

if [ ! -f "$DB" ]; then
    echo "=== First run: seeding in background, starting app immediately ==="

    # Seed and train in background so Streamlit starts within Render's health check window
    (
        echo "[SETUP] Seeding NBA data (90 days)..."
        python3 seed_nba.py --days 90

        echo "[SETUP] Running daily update for all sports..."
        python3 update_today.py

        echo "[SETUP] Training NBA models..."
        python3 predict_team.py --gender N
        python3 predict_matchup.py --gender N

        echo "[SETUP] Training NCAAW models..."
        python3 predict_team.py --gender W
        python3 predict_matchup.py --gender W

        echo "[SETUP] Background setup complete."
    ) &>> setup.log &

    echo "=== Background setup started (PID $!). Check setup.log for progress. ==="
else
    echo "=== DB exists — running daily update ==="
    python3 update_today.py
fi

echo "=== Starting Streamlit ==="
streamlit run main.py \
    --server.port="${PORT:-8501}" \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false
