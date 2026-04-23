"""
features_core.py
─────────────────
Canonical inference-time feature builder shared by all pages and the CLI.
Matches the feature keys and logic used in predict_team.py's engineer_features().

All pages and fetch_prizepicks_lines.py import get_live_features() from here.
This is the single source of truth — changes here propagate everywhere.
"""

import pandas as pd
import numpy as np

# ── Sport-specific defaults ────────────────────────────────────────────────────
# Used when opponent data is unavailable in the DB.
_SPORT_DEFAULTS = {
    "NBA":   {"opp_pace": 100.0, "opp_adj_def_rtg": 110.0, "def_fallback": 115.0},
    "WNBA":  {"opp_pace": 86.0,  "opp_adj_def_rtg": 100.0, "def_fallback": 18.0},
    "NCAAW": {"opp_pace": 70.0,  "opp_adj_def_rtg": 95.0,  "def_fallback": 65.0},
    "NCAAM": {"opp_pace": 70.0,  "opp_adj_def_rtg": 100.0, "def_fallback": 77.0},
}
_DEFAULT_SPORT = _SPORT_DEFAULTS["NBA"]


def _sport_defaults(sport: str) -> dict:
    return _SPORT_DEFAULTS.get(sport.upper(), _DEFAULT_SPORT)


def get_opponent_defense(opponent_name: str, df: pd.DataFrame, sport: str = "NBA") -> float:
    """Total points allowed per game by this team (last 5 games)."""
    fallback = _sport_defaults(sport)["def_fallback"]
    games = df[df["opponent"] == opponent_name]
    if games.empty:
        return fallback
    return float(games.groupby("game_id")["points"].sum().tail(5).mean())


def get_opponent_defense_vs_position(
    opponent_name: str, position, df: pd.DataFrame, sport: str = "NBA",
    league_avg_pace: float = None,
) -> float:
    """Pace-normalized pts allowed per game to players at this position (last 5 games).

    Formula: mean(pts_at_pos / possessions * 100) * league_avg_pace / 100
    This converts raw pts into a per-100-possession efficiency then scales back to
    per-game units using the league average pace, making comparisons across
    fast/slow-paced opponents meaningful.
    Falls back to total team defense when position data is missing.
    """
    if "position" not in df.columns or pd.isna(position) or not position:
        return get_opponent_defense(opponent_name, df, sport=sport)

    pos_games = df[(df["opponent"] == opponent_name) & (df["position"] == position)]
    if pos_games.empty:
        return get_opponent_defense(opponent_name, df, sport=sport)

    pts_at_pos = pos_games.groupby("game_id")["points"].sum()

    # Compute per-game possessions for the opponent team (as offense)
    opp_off = df[df["team_name"] == opponent_name]
    if not opp_off.empty and "fga" in opp_off.columns:
        tg = opp_off.groupby("game_id").agg(
            fga=("fga", "sum"), fta=("fta", "sum"), tov=("tov", "sum")
        )
        tg["poss"] = (tg["fga"] + 0.44 * tg["fta"] + tg["tov"]).clip(lower=1)
        combined = (
            pd.DataFrame({"pts": pts_at_pos})
            .join(tg[["poss"]], how="inner")
            .tail(5)
        )
        if combined.empty:
            return get_opponent_defense(opponent_name, df, sport=sport)

        eff = float((combined["pts"] / combined["poss"] * 100).mean())

        # Resolve league avg pace — compute once if not supplied by caller
        if league_avg_pace is None:
            if "fga" in df.columns:
                all_tg = df.groupby("game_id").agg(
                    fga=("fga", "sum"), fta=("fta", "sum"), tov=("tov", "sum")
                )
                all_tg["poss"] = all_tg["fga"] + 0.44 * all_tg["fta"] + all_tg["tov"]
                league_avg_pace = float(all_tg["poss"].mean()) if not all_tg.empty else _sport_defaults(sport)["opp_pace"]
            else:
                league_avg_pace = _sport_defaults(sport)["opp_pace"]

        return eff * league_avg_pace / 100.0
    else:
        # No possession columns — fall back to raw pts at position
        return float(pts_at_pos.tail(5).mean())


def _season_year(game_date, sport: str) -> int:
    """
    Map a game date to its season year — matches predict_team.py's logic exactly.
    WNBA uses plain calendar year (games May-Oct, all in one year).
    NBA/NCAA use the spring year: Oct-Dec 2024 → season 2025.
    """
    d = pd.Timestamp(game_date)
    if sport.upper() == "WNBA":
        return d.year
    return d.year + 1 if d.month >= 10 else d.year


def _current_season_slice(p_data: pd.DataFrame, sport: str) -> pd.DataFrame:
    """
    Return rows from p_data that belong to the most recent season.
    Matches the season boundary logic used in predict_team.py so inference
    EWMA features are computed the same way the model was trained.
    Falls back to full history if current season has < 5 rows.
    """
    if p_data.empty:
        return p_data
    p_data = p_data.copy()
    p_data["_sy"] = p_data["game_date"].apply(lambda d: _season_year(d, sport))
    current_sy = p_data["_sy"].max()
    current = p_data[p_data["_sy"] == current_sy].drop(columns="_sy")
    full = p_data.drop(columns="_sy")
    return current if len(current) >= 5 else full


def get_live_features(
    p_data: pd.DataFrame,
    opponent_name: str,
    df_full: pd.DataFrame,
    manual_mins: float = None,
    sport: str = "NBA",
) -> dict:
    """
    Build the inference feature dict for a player's next game.

    Parameters
    ----------
    p_data       : All game rows for this player (will be sorted internally).
    opponent_name: The opponent team name as it appears in the DB.
    df_full      : Full dataset for the sport (used for opp context and is_home lookup).
    manual_mins  : Override projected minutes (from UI slider).
    sport        : 'NBA' | 'WNBA' | 'NCAAW' | 'NCAAM' — controls fallback values.

    Returns
    -------
    Feature dict matching the keys in predict_team.py's STAT_FEATURE_MAP.
    Extra keys (not used by a model) are silently ignored during predict().
    """
    defaults = _sport_defaults(sport)

    p_data = p_data.sort_values("game_date").copy()
    p_data["game_date"] = pd.to_datetime(p_data["game_date"])

    # Use within-season data for EWMA + form features to match training logic.
    # Full history is still used for home/away splits and opponent context.
    season_data = _current_season_slice(p_data, sport)

    season_data["ewma_pts"]  = season_data["points"].ewm(span=5, adjust=False).mean()
    season_data["ewma_mins"] = season_data["minutes"].ewm(span=5, adjust=False).mean()
    season_data["ewma_fga"]  = season_data["fga"].ewm(span=5, adjust=False).mean()

    # Sync ewma columns back to p_data for last_game lookup (use season_data directly)
    last_game = season_data.iloc[-1]
    last_5    = season_data.tail(5)
    last_3    = season_data.tail(3)

    # ── Days rest & B2B ───────────────────────────────────────────────────────
    if len(season_data) >= 2:
        days_rest = min(
            int((season_data.iloc[-1]["game_date"] - season_data.iloc[-2]["game_date"]).days), 10
        )
    else:
        days_rest = 2
    is_b2b = 1 if days_rest <= 1 else 0

    # ── is_home: look up last game this player played vs this opponent ─────────
    opp_games = df_full[
        (df_full["player_name"] == season_data.iloc[0]["player_name"])
        & (df_full["opponent"] == opponent_name)
    ]
    if not opp_games.empty and "is_home" in opp_games.columns:
        is_home = int(opp_games.sort_values("game_date").iloc[-1]["is_home"])
    else:
        is_home = 1  # unknown — default to home

    # ── League avg pace (used to pace-normalise position defense) ─────────────
    if "fga" in df_full.columns:
        _tg_all = df_full.groupby("game_id").agg(
            fga=("fga", "sum"), fta=("fta", "sum"), tov=("tov", "sum")
        )
        _tg_all["poss"] = _tg_all["fga"] + 0.44 * _tg_all["fta"] + _tg_all["tov"]
        _league_pace = float(_tg_all["poss"].mean()) if not _tg_all.empty else defaults["opp_pace"]
    else:
        _league_pace = defaults["opp_pace"]

    # ── Opponent defensive context ─────────────────────────────────────────────
    player_position = season_data.iloc[0]["position"] if "position" in season_data.columns else None
    opp_def_rating  = get_opponent_defense_vs_position(
        opponent_name, player_position, df_full, sport=sport, league_avg_pace=_league_pace
    )

    # Opponent pace and pace-adjusted defensive efficiency (last 5 team games)
    opp_games_all = (
        df_full[df_full["team_name"] == opponent_name].copy()
        if opponent_name
        else pd.DataFrame()
    )
    if not opp_games_all.empty:
        opp_team_games = (
            opp_games_all.groupby("game_id")
            .agg(fga=("fga", "sum"), fta=("fta", "sum"), tov=("tov", "sum"), pts=("points", "sum"))
            .sort_index()
            .tail(5)
        )
        opp_pace = float(
            (opp_team_games["fga"] + 0.44 * opp_team_games["fta"] + opp_team_games["tov"]).mean()
        )
        opp_as_def = (
            df_full[df_full["opponent"] == opponent_name]
            .groupby("game_id")
            .agg(
                pts_scored=("points", "sum"),
                fga=("fga", "sum"),
                fta=("fta", "sum"),
                tov=("tov", "sum"),
            )
            .tail(5)
        )
        if not opp_as_def.empty:
            possessions = (
                opp_as_def["fga"] + 0.44 * opp_as_def["fta"] + opp_as_def["tov"]
            ).clip(lower=1)
            opp_adj_def_rtg = float((opp_as_def["pts_scored"] / possessions * 100).mean())
        else:
            opp_adj_def_rtg = defaults["opp_adj_def_rtg"]
    else:
        opp_pace        = defaults["opp_pace"]
        opp_adj_def_rtg = defaults["opp_adj_def_rtg"]

    # ── Variance features ──────────────────────────────────────────────────────
    pts_std = float(last_5["points"].std() or 0.0)

    has_reb = "rebounds" in season_data.columns
    has_ast = "assists"  in season_data.columns
    has_stl = "steals"   in season_data.columns
    has_blk = "blocks"   in season_data.columns
    has_3pm = "threepm"  in season_data.columns

    reb_std_last_5     = float(last_5["rebounds"].std() or 0.0) if has_reb else 0.0
    ast_std_last_5     = float(last_5["assists"].std()  or 0.0) if has_ast else 0.0
    stl_std_last_5     = float(last_5["steals"].std()   or 0.0) if has_stl else 0.0
    blk_std_last_5     = float(last_5["blocks"].std()   or 0.0) if has_blk else 0.0
    threepm_std_last_5 = float(last_5["threepm"].std()  or 0.0) if has_3pm else 0.0
    if np.isnan(reb_std_last_5):     reb_std_last_5     = 0.0
    if np.isnan(ast_std_last_5):     ast_std_last_5     = 0.0
    if np.isnan(stl_std_last_5):     stl_std_last_5     = 0.0
    if np.isnan(blk_std_last_5):     blk_std_last_5     = 0.0
    if np.isnan(threepm_std_last_5): threepm_std_last_5 = 0.0

    # ── EWMA for all stat types — within-season only (matches training) ────────
    ewma_reb = float(season_data["rebounds"].ewm(span=5, adjust=False).mean().iloc[-1]) if has_reb else 0.0
    ewma_ast = float(season_data["assists"].ewm(span=5, adjust=False).mean().iloc[-1])  if has_ast else 0.0
    ewma_stl = float(season_data["steals"].ewm(span=5, adjust=False).mean().iloc[-1])   if has_stl else 0.0
    ewma_blk = float(season_data["blocks"].ewm(span=5, adjust=False).mean().iloc[-1])   if has_blk else 0.0
    ewma_3pm = float(season_data["threepm"].ewm(span=5, adjust=False).mean().iloc[-1])  if has_3pm else 0.0

    # ── Volume / form features ─────────────────────────────────────────────────
    pts_last_3  = float(last_3["points"].mean())
    mins_last_3 = max(float(last_3["minutes"].mean()), 1.0)
    pts_last_5  = float(last_5["points"].mean())
    mins_last_5 = max(float(last_5["minutes"].mean()), 1.0)
    fta_last_3  = float(last_3["fta"].mean()) if "fta" in last_3.columns else 0.0
    tov_last_3  = float(last_3["tov"].mean()) if "tov" in last_3.columns else 0.0
    fga_last_3  = float(last_3["fga"].mean()) if "fga" in last_3.columns else 0.0
    usg_proxy    = (fga_last_3 + 0.44 * fta_last_3 + tov_last_3) / (mins_last_3 + 1.0)
    volume_proxy = usg_proxy * mins_last_3
    form_trend   = (pts_last_3 / mins_last_3) - (pts_last_5 / mins_last_5)

    # ── Season averages — within-season only (matches training) ───────────────
    season_avg_pts = float(season_data["points"].mean())
    season_avg_reb = float(season_data["rebounds"].mean()) if has_reb else 0.0
    season_avg_ast = float(season_data["assists"].mean())  if has_ast else 0.0
    season_avg_stl = float(season_data["steals"].mean())   if has_stl else 0.0
    season_avg_blk = float(season_data["blocks"].mean())   if has_blk else 0.0
    season_avg_3pm = float(season_data["threepm"].mean())  if has_3pm else 0.0

    # ── Home/away splits — use full history for stability ─────────────────────
    home_games = p_data[p_data["is_home"] == 1] if "is_home" in p_data.columns else pd.DataFrame()
    away_games = p_data[p_data["is_home"] == 0] if "is_home" in p_data.columns else pd.DataFrame()
    player_home_avg_pts = float(home_games["points"].mean()) if len(home_games) >= 3 else season_avg_pts
    player_away_avg_pts = float(away_games["points"].mean()) if len(away_games) >= 3 else season_avg_pts
    home_away_split     = player_home_avg_pts - player_away_avg_pts

    ewma_mins = manual_mins if manual_mins is not None else float(last_game["ewma_mins"])

    return {
        "ewma_pts":            float(last_game["ewma_pts"]),
        "ewma_mins":           ewma_mins,
        "ewma_fga":            float(last_game["ewma_fga"]),
        "ewma_reb":            ewma_reb,
        "ewma_ast":            ewma_ast,
        "ewma_stl":            ewma_stl,
        "ewma_blk":            ewma_blk,
        "ewma_3pm":            ewma_3pm,
        "is_home":             is_home,
        "is_b2b":              is_b2b,
        "pts_std_last_5":      pts_std,
        "reb_std_last_5":      reb_std_last_5,
        "ast_std_last_5":      ast_std_last_5,
        "stl_std_last_5":      stl_std_last_5,
        "blk_std_last_5":      blk_std_last_5,
        "threepm_std_last_5":  threepm_std_last_5,
        "days_rest":           days_rest,
        "opp_def_vs_position": opp_def_rating,
        "opp_adj_def_rtg":     opp_adj_def_rtg,
        "opp_pace":            opp_pace,
        "player_home_avg_pts": player_home_avg_pts,
        "player_away_avg_pts": player_away_avg_pts,
        "home_away_split":     home_away_split,
        "fta_last_3":          fta_last_3,
        "tov_last_3":          tov_last_3,
        "volume_proxy":        volume_proxy,
        "form_trend":          form_trend,
        "season_avg_pts":      season_avg_pts,
        "season_avg_reb":      season_avg_reb,
        "season_avg_ast":      season_avg_ast,
        "season_avg_stl":      season_avg_stl,
        "season_avg_blk":      season_avg_blk,
        "season_avg_3pm":      season_avg_3pm,
    }
