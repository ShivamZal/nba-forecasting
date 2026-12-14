"""Project-wide settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
LOG_DIR = ROOT / "data" / "logs"
DB_PATH = PROC_DIR / "nba.duckdb"

# ESPN season label = the year the season ends (2027 = 2026-27).
BURN_IN_SEASONS = [2023, 2024]          # used to warm up ratings / train only
SCOPE_SEASONS = [2025, 2026, 2027]      # last 2 completed + current
CURRENT_SEASON = 2027

SOURCE_BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
SOURCE_FILES = {
    "schedule": "espn_nba_schedules/nba_schedule_{season}.parquet",
    "team_box": "espn_nba_team_boxscores/team_box_{season}.parquet",
    "player_box": "espn_nba_player_boxscores/player_box_{season}.parquet",
}
SOURCE_LABEL = "sportsdataverse / hoopR NBA data (ESPN-sourced), free & open"

# season_type codes in the ESPN data
SEASON_TYPES = {1: "Preseason", 2: "Regular season", 3: "Playoffs", 5: "Play-in"}
