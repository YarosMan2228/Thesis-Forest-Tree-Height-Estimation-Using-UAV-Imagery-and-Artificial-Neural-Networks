# Heights measured with the drone (thesis Sections 5.4.2, 7.8.3; Table 5.3, Table 7.11, Fig. 7.4)

Work of 02.11.2026, moved here from a temporary folder on 05.11.2026 (paths changed, logic unchanged).
Run from the project root with `.venv/Scripts/python`; inputs are the raw DJI Neo 2 photos in `data/drone_lv/raw/` and the
tree tops of the flights in `runs/`; results go to `docs/drone_measured_heights/`.

1. `own_heights.py uzvaras 5 1` and `own_heights.py mezaparks 5 1` - skyline of every side photo (camera near horizontal),
   elevation angle of the crown top, h = Z0 + H + D*tan(theta) - z_ground (formula 5.1); writes `cols_<site>_t5.csv`,
   `trees_<site>.csv`. Arguments: site, tolerance to the ALS-2013 top (m), minimal angle theta (deg).
2. `analysis3.py`, `analysis4.py` - match with the model predictions of the final test / fine-tuning folds -> `own_all_t5.csv`.
3. `analysis5.py` - trees within 60 m and theta <= 15 deg, duplicates removed -> `own_heights_all.csv` (64 trees; 15 with
   model estimates: fine-tuned RMSE 3.99 m, K2 10.33 m).
4. `figs2.py` - Fig. 7.4.
5. `recount_707.py` (journal 707) - on the corrected camera heading (journal 643; inputs in `runs/relabel_643/drone_heights/`): trees
   measured from more than one photograph and the spread of their heights, and what the 5 m acceptance window removes ->
   `runs/relabel_643/drone_heights/recount_707.json`. The old heading is recomputed as a check (16 trees, 1.48 m of journal 624).
