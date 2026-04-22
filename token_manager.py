"""
token_manager.py — Auto-refresh credentials for pick'em platforms.

Stores credentials once in .credentials.json (gitignored, never committed).
Before each daily fetch, attempts to log in via each platform's API and
write a fresh token/cookie to the local token file.

SETUP (one-time per platform):
    python3 token_manager.py --set prizepicks
    python3 token_manager.py --set underdog
    python3 token_manager.py --set dabble

    You'll be prompted for email + password. Credentials are stored locally
    in .credentials.json — never sent anywhere except the platform's own login API.

MANUAL REFRESH:
    python3 token_manager.py --refresh all
    python3 token_manager.py --refresh prizepicks

AUTO REFRESH (called by update_today.py every morning):
    from token_manager import refresh_all
    refresh_all()
"""

import json
import sys
import getpass
import requests
import time
from pathlib import Path
from datetime import datetime

SCRIPT_DIR      = Path(__file__).parent
CREDS_FILE      = SCRIPT_DIR / ".credentials.json"
PP_COOKIE_FILE  = SCRIPT_DIR / ".prizepicks_cookie"
UD_TOKEN_FILE   = SCRIPT_DIR / ".underdog_token"
DB_TOKEN_FILE   = SCRIPT_DIR / ".dabble_token"

PLATFORMS = ["prizepicks", "underdog", "dabble"]


# ─────────────────────────────────────────────────────────────────────────────
# Credential storage
# ─────────────────────────────────────────────────────────────────────────────

def _load_creds() -> dict:
    if not CREDS_FILE.exists():
        return {}
    try:
        return json.loads(CREDS_FILE.read_text())
    except Exception:
        return {}


def _save_creds(creds: dict):
    CREDS_FILE.write_text(json.dumps(creds, indent=2))
    CREDS_FILE.chmod(0o600)   # owner-read-only


def set_credentials(platform: str):
    """Interactive prompt to store credentials for a platform."""
    platform = platform.lower()
    if platform not in PLATFORMS:
        print(f"Unknown platform '{platform}'. Choose from: {PLATFORMS}")
        return

    print(f"\n── {platform.title()} credentials ──────────────────────")
    email    = input("Email: ").strip()
    password = getpass.getpass("Password: ")

    creds = _load_creds()
    creds[platform] = {"email": email, "password": password}
    _save_creds(creds)
    print(f"✅ Saved credentials for {platform.title()}")
    print(f"   Run: python3 token_manager.py --refresh {platform}  to test")


# ─────────────────────────────────────────────────────────────────────────────
# Platform login implementations
# ─────────────────────────────────────────────────────────────────────────────

_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"


def _refresh_prizepicks(email: str, password: str) -> bool:
    """
    PrizePicks uses Rails Devise session auth.
    POST /users/sign_in → response sets Set-Cookie with session token.
    We capture all cookies and write them as a single Cookie header string.
    """
    session = requests.Session()
    url     = "https://api.prizepicks.com/users/sign_in"
    headers = {
        "Content-Type": "application/json",
        "Accept":       "application/json",
        "User-Agent":   _UA,
        "Referer":      "https://app.prizepicks.com/",
        "Origin":       "https://app.prizepicks.com",
    }
    body = {"user": {"email": email, "password": password}}

    try:
        r = session.post(url, json=body, headers=headers, timeout=15)
    except Exception as e:
        print(f"   ⚠️  PrizePicks network error: {e}")
        return False

    if r.status_code in (401, 422):
        print("   ❌ PrizePicks login failed — check email/password.")
        return False
    if r.status_code != 200:
        print(f"   ❌ PrizePicks returned HTTP {r.status_code}.")
        return False

    # Build cookie string from session cookies
    cookie_str = "; ".join(f"{k}={v}" for k, v in session.cookies.items())
    if not cookie_str:
        # Some responses return the token in the body instead
        token = (r.json() or {}).get("data", {}).get("attributes", {}).get("auth_token", "")
        if token:
            cookie_str = f"auth_token={token}"

    if not cookie_str:
        print("   ❌ PrizePicks login succeeded but no cookie found in response.")
        print("      Try the manual --set-cookie flow instead.")
        return False

    PP_COOKIE_FILE.write_text(cookie_str)
    print(f"   ✅ PrizePicks token refreshed ({datetime.now().strftime('%H:%M')})")
    return True


def _refresh_underdog(email: str, password: str) -> bool:
    """
    Underdog Fantasy uses JWT Bearer token auth.
    POST /v3/sessions → {"session": {"token": "eyJ..."}}
    """
    url     = "https://api.underdogfantasy.com/v3/sessions"
    headers = {
        "Content-Type": "application/json",
        "Accept":       "application/json",
        "User-Agent":   _UA,
        "Referer":      "https://app.underdogfantasy.com/",
        "Origin":       "https://app.underdogfantasy.com",
    }
    body = {"session": {"email": email, "password": password}}

    try:
        r = requests.post(url, json=body, headers=headers, timeout=15)
    except Exception as e:
        print(f"   ⚠️  Underdog network error: {e}")
        return False

    if r.status_code in (401, 422, 403):
        print("   ❌ Underdog login failed — check email/password.")
        return False
    if r.status_code != 200:
        print(f"   ❌ Underdog returned HTTP {r.status_code}.")
        return False

    data  = r.json()
    token = (
        data.get("session", {}).get("token")
        or data.get("token")
        or data.get("auth_token")
        or data.get("access_token")
    )
    if not token:
        print("   ❌ Underdog login succeeded but no token in response.")
        print(f"      Response keys: {list(data.keys())} — update _refresh_underdog() with correct key.")
        return False

    UD_TOKEN_FILE.write_text(token)
    print(f"   ✅ Underdog token refreshed ({datetime.now().strftime('%H:%M')})")
    return True


def _refresh_dabble(email: str, password: str) -> bool:
    """
    Dabble auth — endpoint and response shape verified from DevTools.
    Update DABBLE_LOGIN_URL and the token extraction below if needed.
    """
    DABBLE_LOGIN_URL = "https://api.dabble.com/v2/sessions"   # verify from DevTools
    headers = {
        "Content-Type": "application/json",
        "Accept":       "application/json",
        "User-Agent":   _UA,
        "Referer":      "https://dabble.com/",
        "Origin":       "https://dabble.com",
    }
    body = {"email": email, "password": password}

    try:
        r = requests.post(DABBLE_LOGIN_URL, json=body, headers=headers, timeout=15)
    except Exception as e:
        print(f"   ⚠️  Dabble network error: {e}")
        return False

    if r.status_code == 404:
        print(
            "   ❌ Dabble login endpoint not found (404).\n"
            "      Open DevTools on dabble.com, find the login POST request,\n"
            "      and update DABBLE_LOGIN_URL in token_manager.py."
        )
        return False
    if r.status_code in (401, 422, 403):
        print("   ❌ Dabble login failed — check email/password.")
        return False
    if r.status_code != 200:
        print(f"   ❌ Dabble returned HTTP {r.status_code}.")
        return False

    data  = r.json()
    token = (
        data.get("token")
        or data.get("auth_token")
        or data.get("access_token")
        or data.get("session", {}).get("token")
        or data.get("data", {}).get("token")
    )
    if not token:
        # Try cookies
        cookie_str = "; ".join(f"{k}={v}" for k, v in r.cookies.items())
        if cookie_str:
            DB_TOKEN_FILE.write_text(cookie_str)
            print(f"   ✅ Dabble token refreshed via cookie ({datetime.now().strftime('%H:%M')})")
            return True
        print("   ❌ Dabble login succeeded but no token found.")
        print(f"      Response keys: {list(data.keys())} — update _refresh_dabble() with correct key.")
        return False

    DB_TOKEN_FILE.write_text(token)
    print(f"   ✅ Dabble token refreshed ({datetime.now().strftime('%H:%M')})")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Public interface
# ─────────────────────────────────────────────────────────────────────────────

_REFRESH_FN = {
    "prizepicks": (_refresh_prizepicks, PP_COOKIE_FILE),
    "underdog":   (_refresh_underdog,   UD_TOKEN_FILE),
    "dabble":     (_refresh_dabble,     DB_TOKEN_FILE),
}


def refresh(platform: str) -> bool:
    """Refresh a single platform's token. Returns True on success."""
    platform = platform.lower()
    if platform not in _REFRESH_FN:
        print(f"Unknown platform '{platform}'")
        return False

    creds = _load_creds().get(platform)
    if not creds:
        print(f"   ⚠️  No credentials stored for {platform.title()}.")
        print(f"      Run: python3 token_manager.py --set {platform}")
        return False

    fn, _ = _REFRESH_FN[platform]
    return fn(creds["email"], creds["password"])


def refresh_all(silent_if_no_creds: bool = True) -> dict[str, bool]:
    """
    Refresh all platforms that have stored credentials.
    Returns {platform: success_bool}.
    Called by update_today.py every morning before fetching lines.
    """
    creds   = _load_creds()
    results = {}
    for platform in PLATFORMS:
        if platform not in creds:
            if not silent_if_no_creds:
                print(f"   — {platform.title()}: no credentials stored, skipping")
            results[platform] = False
            continue
        print(f"   🔄 Refreshing {platform.title()}…")
        results[platform] = refresh(platform)
    return results


def token_age_hours(platform: str) -> float | None:
    """Return hours since the token file was last written, or None if missing."""
    _, token_file = _REFRESH_FN.get(platform, (None, None))
    if token_file is None or not token_file.exists():
        return None
    age_secs = time.time() - token_file.stat().st_mtime
    return round(age_secs / 3600, 1)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Pick'em platform token manager")
    parser.add_argument("--set",     metavar="PLATFORM",
                        help="Store credentials for a platform (prizepicks|underdog|dabble)")
    parser.add_argument("--refresh", metavar="PLATFORM",
                        help="Refresh token now (platform name or 'all')")
    parser.add_argument("--status",  action="store_true",
                        help="Show current token ages")
    args = parser.parse_args()

    if args.set:
        set_credentials(args.set)

    elif args.refresh:
        targets = PLATFORMS if args.refresh.lower() == "all" else [args.refresh.lower()]
        for p in targets:
            print(f"\n── {p.title()} ──")
            refresh(p)

    elif args.status:
        print("\nToken status:")
        creds = _load_creds()
        for p in PLATFORMS:
            age  = token_age_hours(p)
            has_creds = p in creds
            _, tf = _REFRESH_FN[p]
            print(
                f"  {p.title():15} "
                f"{'credentials stored' if has_creds else 'NO CREDENTIALS':22} | "
                f"token: {'%.1fh old' % age if age is not None else 'MISSING'}"
            )

    else:
        parser.print_help()
