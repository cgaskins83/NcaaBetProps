# tournament_utils.py
# Tournament-aware prediction utilities.
# Conference tournament dates verified from official sources, March 2026.

import pandas as pd
from datetime import datetime

# ------------------------------------------------------------------ #
# 2025-26 Conference Tournament Windows — VERIFIED DATES              #
# ------------------------------------------------------------------ #
CONFERENCE_TOURNAMENTS = {
    # Power conferences (all neutral site)
    "ACC":          ("2026-03-04", "2026-03-08"),   # Gas South Arena, Duluth GA
    "SEC":          ("2026-03-04", "2026-03-08"),   # Bon Secours Arena, Greenville SC
    "Big Ten":      ("2026-03-04", "2026-03-08"),   # Gainbridge Fieldhouse, Indianapolis
    "Big 12":       ("2026-03-04", "2026-03-09"),   # T-Mobile Center, Kansas City (BYU ext.)
    "Big East":     ("2026-03-06", "2026-03-09"),   # Mohegan Sun Arena, Uncasville CT
    "WCC":          ("2026-03-05", "2026-03-10"),   # Orleans Arena, Las Vegas
    "Sun Belt":     ("2026-03-03", "2026-03-09"),   # Pensacola Bay Center, Pensacola FL
    # Mid-majors — dates estimated from Champ Week reporting (Mar 7-15 window)
    "AAC":          ("2026-03-07", "2026-03-10"),
    "Mountain West":("2026-03-04", "2026-03-07"),
    "Atlantic 10":  ("2026-03-07", "2026-03-10"),
    "MAC":          ("2026-03-11", "2026-03-14"),
    "MAAC":         ("2026-03-08", "2026-03-11"),
    "CAA":          ("2026-03-07", "2026-03-10"),
    "SoCon":        ("2026-03-06", "2026-03-09"),
    "OVC":          ("2026-03-07", "2026-03-10"),
    "Horizon":      ("2026-03-02", "2026-03-07"),   # Champ Week opens Mar 2
    "MVC":          ("2026-03-11", "2026-03-15"),
    "Summit":       ("2026-03-10", "2026-03-13"),
    "WAC":          ("2026-03-10", "2026-03-14"),
    "Big West":     ("2026-03-11", "2026-03-15"),
    "Big South":    ("2026-03-11", "2026-03-15"),
    "NEC":          ("2026-03-07", "2026-03-14"),
    "Patriot":      ("2026-03-07", "2026-03-14"),
    "America East": ("2026-03-07", "2026-03-15"),
    "Ivy":          ("2026-03-14", "2026-03-16"),
    "ASUN":         ("2026-03-07", "2026-03-10"),
    "C-USA":        ("2026-03-11", "2026-03-15"),
    "Southland":    ("2026-03-11", "2026-03-14"),
    "MEAC":         ("2026-03-11", "2026-03-15"),
    "SWAC":         ("2026-03-12", "2026-03-16"),
}

# NCAA Tournament windows — WOMENS and MENS have different dates
# WOMENS: Selection Sun Mar 15, First Four Mar 20, Championship Apr 5 (Columbus OH)
NCAA_W_TOURNEY_START = datetime(2026, 3, 20)
NCAA_W_TOURNEY_END   = datetime(2026, 4, 5)

# MENS: Selection Sun Mar 15, First Four Mar 18, Final Four Apr 4-6 (San Antonio TX)
NCAA_M_TOURNEY_START = datetime(2026, 3, 19)
NCAA_M_TOURNEY_END   = datetime(2026, 4, 7)

# Legacy alias — defaults to womens for backwards compatibility
NCAA_TOURNEY_START = NCAA_W_TOURNEY_START
NCAA_TOURNEY_END   = NCAA_W_TOURNEY_END

# ------------------------------------------------------------------ #
# Team → Conference mapping                                           #
# ------------------------------------------------------------------ #
TEAM_CONFERENCE = {
    # ACC
    "Duke": "ACC", "North Carolina": "ACC", "Virginia": "ACC",
    "Virginia Tech": "ACC", "NC State": "ACC", "Syracuse": "ACC",
    "Pittsburgh": "ACC", "Louisville": "ACC", "Notre Dame": "ACC",
    "Clemson": "ACC", "Wake Forest": "ACC", "Georgia Tech": "ACC",
    "Boston College": "ACC", "Florida State": "ACC", "Stanford": "ACC",
    "California": "ACC", "Miami": "ACC", "SMU": "ACC",
    # SEC
    "South Carolina": "SEC", "LSU": "SEC", "Tennessee": "SEC",
    "Georgia": "SEC", "Alabama": "SEC", "Mississippi St": "SEC",
    "Ole Miss": "SEC", "Kentucky": "SEC", "Vanderbilt": "SEC",
    "Florida": "SEC", "Missouri": "SEC", "Texas A&M": "SEC",
    "Arkansas": "SEC", "Auburn": "SEC", "Oklahoma": "SEC",
    "Texas": "SEC",
    # Big Ten
    "UCLA": "Big Ten", "Iowa": "Big Ten", "Michigan": "Big Ten",
    "Michigan State": "Big Ten", "Ohio State": "Big Ten", "Indiana": "Big Ten",
    "Purdue": "Big Ten", "Nebraska": "Big Ten", "Minnesota": "Big Ten",
    "Wisconsin": "Big Ten", "Penn State": "Big Ten", "Northwestern": "Big Ten",
    "Illinois": "Big Ten", "Maryland": "Big Ten", "Rutgers": "Big Ten",
    "USC": "Big Ten", "Washington": "Big Ten", "Oregon": "Big Ten",
    # Big 12
    "Baylor": "Big 12", "Texas Tech": "Big 12", "TCU": "Big 12",
    "Kansas": "Big 12", "Oklahoma St.": "Big 12", "Iowa State": "Big 12",
    "West Virginia": "Big 12", "Kansas State": "Big 12",
    "Cincinnati": "Big 12", "Houston": "Big 12", "UCF": "Big 12",
    "BYU": "Big 12", "Utah": "Big 12", "Colorado": "Big 12",
    # Big East
    "UConn": "Big East", "Marquette": "Big East", "Creighton": "Big East",
    "Villanova": "Big East", "Providence": "Big East", "Xavier": "Big East",
    "Georgetown": "Big East", "Seton Hall": "Big East",
    "DePaul": "Big East", "Butler": "Big East",
    # WCC
    "Gonzaga": "WCC", "Saint Mary's": "WCC", "Portland": "WCC",
    "Santa Clara": "WCC", "Pepperdine": "WCC", "San Francisco": "WCC",
    "San Diego": "WCC", "Pacific": "WCC", "LMU": "WCC",
    "Oregon State": "WCC", "Washington State": "WCC",
    # Sun Belt
    "Georgia Southern": "Sun Belt", "Troy": "Sun Belt",
    "Arkansas State": "Sun Belt", "James Madison": "Sun Belt",
    "Marshall": "Sun Belt", "Old Dominion": "Sun Belt",
    "Texas State": "Sun Belt", "Southern Miss": "Sun Belt",
    "Coastal Carolina": "Sun Belt", "South Alabama": "Sun Belt",
    "Georgia State": "Sun Belt", "Louisiana": "Sun Belt",
    "App State": "Sun Belt", "ULM": "Sun Belt",
}


def get_team_conference(team_name: str) -> str:
    return TEAM_CONFERENCE.get(team_name, "Unknown")


def _get_window(conference: str):
    w = CONFERENCE_TOURNAMENTS.get(conference)
    if not w:
        return None, None
    return datetime.strptime(w[0], "%Y-%m-%d"), datetime.strptime(w[1], "%Y-%m-%d")


def is_tournament_period(date=None, gender: str = 'W') -> bool:
    """Returns True if date falls in the NCAA Tournament window for the given gender."""
    d = _parse(date)
    if gender.upper() == 'M':
        return NCAA_M_TOURNEY_START <= d <= NCAA_M_TOURNEY_END
    return NCAA_W_TOURNEY_START <= d <= NCAA_W_TOURNEY_END


def is_conference_tourney_period(date=None) -> bool:
    d = _parse(date)
    for w in CONFERENCE_TOURNAMENTS.values():
        if not w:
            continue
        if datetime.strptime(w[0], "%Y-%m-%d") <= d <= datetime.strptime(w[1], "%Y-%m-%d"):
            return True
    return False


def get_tournament_game_flag(home_team: str, away_team: str, date=None, gender: str = 'W') -> int:
    """
    Returns 1 if this game is a neutral-site tournament game.
    Checks each team's specific conference window first, then NCAA tourney.
    gender='W' or 'M' selects the correct tournament window.
    """
    d = _parse(date)
    if is_tournament_period(d, gender=gender):
        return 1
    for team in [home_team, away_team]:
        conf = get_team_conference(team)
        start, end = _get_window(conf)
        if start and start <= d <= end:
            return 1
    return 0


def adjust_tournament_prediction(raw_margin: float, is_neutral_site: bool = True) -> float:
    """
    Applies neutral-site adjustments to a raw margin prediction.
    Removes home court value (~3.5 pts) and compresses margins (~15%).
    """
    margin = raw_margin
    if is_neutral_site:
        margin -= 3.5
    margin *= 0.85
    return margin


def get_tournament_context_message(home_team: str, away_team: str, date=None, gender: str = 'W') -> str:
    """Returns a UI banner string when tournament adjustments are active."""
    d = _parse(date)
    label = "NCAA Tournament" if gender.upper() == 'W' else "NCAA Men's Tournament"

    if is_tournament_period(d, gender=gender):
        return (
            f"🏆 **{label}** — Neutral site: -3.5 pt home adjustment, "
            "margins compressed 15%."
        )

    active = []
    for team in [home_team, away_team]:
        conf = get_team_conference(team)
        start, end = _get_window(conf)
        if start and start <= d <= end and conf not in active:
            active.append(conf)

    if active:
        label = " / ".join(active)
        return (
            f"⚠️ **{label} Tournament** — Neutral site: -3.5 pt home adjustment applied. "
            "Recent EWMA may reflect hot-streak noise from conference play."
        )
    return ""


def _parse(date):
    if date is None:
        return datetime.now()
    if isinstance(date, str):
        return pd.to_datetime(date).to_pydatetime()
    if hasattr(date, 'to_pydatetime'):
        return date.to_pydatetime()
    return date
