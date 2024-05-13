"""Data loader for day-level IDS CSV files."""

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def load_config(path: str = "config/experiments.yaml") -> dict:
    full_path = PROJECT_ROOT / path
    with open(full_path) as f:
        return yaml.safe_load(f)


def get_day_path(day_id: int, config: Optional[dict] = None) -> Path:
    """Return the CSV path for a given day id."""
    if config is None:
        config = load_config()
    if day_id in config["datasets"]["ids2017_days"]:
        base = Path(config["datasets"]["ids2017_dir"])
    else:
        base = Path(config["datasets"]["ids2018_dir"])
    fname = config["datasets"]["day_pattern"].format(day_id=day_id)
    return base / fname


def load_day(day_id: int, config: Optional[dict] = None) -> pd.DataFrame:
    """Load a single day as a DataFrame."""
    path = get_day_path(day_id, config)
    if not path.exists():
        raise FileNotFoundError(f"Day file not found: {path}")
    return pd.read_csv(path)


def load_all_days(config: Optional[dict] = None) -> Dict[int, pd.DataFrame]:
    """Load all available day files into a dictionary {day_id: df}."""
    if config is None:
        config = load_config()
    days = {}
    for day_id in config["datasets"]["all_days"]:
        try:
            days[day_id] = load_day(day_id, config)
        except FileNotFoundError:
            continue
    if not days:
        raise FileNotFoundError("No day files found in data/ directories.")
    return days


def split_benign_attack(df: pd.DataFrame, benign_label: str = "BENIGN") -> tuple:
    """Split a DataFrame into benign and attack DataFrames.

    Returns
    -------
    benign_df, attack_df : tuple of pd.DataFrame
    """
    benign_mask = df["Label"] == benign_label
    benign_df = df[benign_mask].copy()
    attack_df = df[~benign_mask].copy()
    return benign_df, attack_df
