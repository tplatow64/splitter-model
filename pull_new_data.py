import pandas as pd
from pathlib import Path
from pybaseball import statcast, cache

cache.enable()  # pybaseball's own cache helps if a pull gets interrupted

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

def fetch_season(year, start, end, force=False):
    path = DATA_DIR / f"statcast_{year}.parquet"
    if path.exists() and not force:
        print(f"{path} already exists, skipping")
        return
    df = statcast(start, end)
    df = df[df["game_type"] == "R"]          # regular season only
    df.to_parquet(path, index=False)
    print(f"Saved {len(df):,} rows to {path}")

fetch_season(2024, "2024-03-20", "2024-10-01")
fetch_season(2025, "2025-03-18", "2025-09-30")
fetch_season(2026, "2026-03-25", "2026-09-30")