"""Shared constants: paths, column names, random seed."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "airfoil_self_noise.dat"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "report" / "figures"

SEED = 42

FEATURES = [
    "frequency_hz",
    "angle_of_attack_deg",
    "chord_length_m",
    "velocity_m_s",
    "displacement_thickness_m",
]
TARGET = "sound_pressure_db"
COLUMNS = FEATURES + [TARGET]
