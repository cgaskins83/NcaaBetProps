#!/usr/bin/env bash
# Render startup script
# Strategy: start Streamlit immediately so Render's health check passes,
# then seed + train in the background on first run.
# On subsequent deploys: run daily update, retrain any missing models in background.

set -e

DB="${DB_PATH:-ncaa_wbk_props.db}"
LOG="setup.log"

# Ensure the persistent disk directory exists
mkdir -p "$(dirname "$DB")"

if [ ! -f "$DB" ]; then
    echo "=== First run: seeding in background, starting app immediately ==="

    (
        echo "[SETUP] Seeding NBA data (90 days)..."
        python3 seed_nba.py --days 90

        echo "[SETUP] Seeding NCAAW historical data..."
        python3 seed_db.py

        echo "[SETUP] Seeding NCAAM historical data..."
        python3 seed_ncaam.py

        echo "[SETUP] Seeding WNBA historical data (3 seasons)..."
        python3 seed_wnba.py --days 1095

        echo "[SETUP] Running daily update for all sports..."
        python3 update_today.py

        echo "[SETUP] Training NBA models..."
        python3 predict_team.py --gender N
        python3 predict_matchup.py --gender N

        echo "[SETUP] Training NCAAW models..."
        python3 predict_team.py --gender W
        python3 predict_matchup.py --gender W

        echo "[SETUP] Training NCAAM models..."
        python3 predict_team.py --gender M
        python3 predict_matchup.py --gender M

        echo "[SETUP] Background setup complete."
    ) &>> "$LOG" &

    echo "=== Background setup started (PID $!). Check $LOG for progress. ==="
else
    echo "=== DB exists — running daily update ==="
    python3 update_today.py

    # Retrain in background if any model files are missing
    (
        NEEDS_TRAIN=0
        for g in n w m b; do
            for stat in "" "_reb" "_ast"; do
                for tier in floor median ceiling; do
                    if [ ! -f "fmr_plyr_${g}${stat}_${tier}_model.joblib" ]; then
                        NEEDS_TRAIN=1
                    fi
                done
            done
        done

        if [ "$NEEDS_TRAIN" -eq 1 ]; then
            echo "[RETRAIN] Missing models detected — retraining all genders..."
            for gender in N W M; do
                python3 predict_team.py --gender "$gender" && python3 predict_matchup.py --gender "$gender"
            done
            echo "[RETRAIN] Complete."
        else
            echo "[RETRAIN] All models present — skipping retrain."
        fi
    ) &>> "$LOG" &
fi

echo "=== Starting Streamlit ==="
streamlit run Home.py \
    --server.port="${PORT:-8501}" \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false
