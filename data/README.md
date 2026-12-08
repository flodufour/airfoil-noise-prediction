# Data

`raw/airfoil_self_noise.dat` — UCI Airfoil Self-Noise (Brooks, Pope & Marcolini, 1989),
doi:10.24432/C5VW2C, licence CC BY 4.0. Downloaded 29 Nov 2026.

- Tab-separated, no header, 1,503 rows x 6 columns
- MD5: `b12d5b7b475ec7b3971d97f21e377414`

| # | Column (in `src/config.py`) | Unit |
|---|---|---|
| 1 | frequency_hz | Hz |
| 2 | angle_of_attack_deg | degrees |
| 3 | chord_length_m | m |
| 4 | velocity_m_s | m/s |
| 5 | displacement_thickness_m | m (suction side) |
| 6 | **sound_pressure_db** (target) | dB |

The raw file is never modified. Any cleaning happens in code, after the train/test split.
