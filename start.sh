#!/usr/bin/env bash
# Render startup script
# On first deploy (or if DB is on a fresh persistent disk): seed + train.
# On subsequent deploys: skip seeding, just start the app.

set -e

DB="ncaa_wbk_props.db"

if [ ! -f "$DB" ]; then
    echo "=== First run: seeding database ==="
    python3 seed_nba.py --days 180
    python3 seed_wnba.py --days 365
    python3 update_today.py

    echo "=== Training models ==="
    python3 predict_team.py --gender W
    python3 predict_team.py --gender N
    python3 predict_matchup.py --gender W
    python3 predict_matchup.py --gender N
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
