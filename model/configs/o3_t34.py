"""
O3, tuned settings from Optuna trial 34 (study tune_o3_base, fold 0, val loss 0.2007).
One of the top 3 trials; all 10 folds are run for each and the final choice is made by mean validation loss.
Run all 10 folds with:  python training_loop.py --config o3_t34 --fold-type SPATIAL
"""

CONFIG = {
    # ---- data ----
    "TARG_VAR": "O3",
    "OBS_VARS": [
        # HRRR at the monitor
        "hrrr_blh", "hrrr_ssrd", "hrrr_sp", "hrrr_gust", "hrrr_shf",
        "hrrr_tskin", "hrrr_snowc", "hrrr_mslp", "hrrr_t2m", "hrrr_q2m",
        "hrrr_u10", "hrrr_v10", "hrrr_u80", "hrrr_v80",
        "hrrr_tcc", "hrrr_lcc", "hrrr_smoke_sfc", "hrrr_smoke_col", "hrrr_soilm",
        # TEMPO over the monitor, current hour
        "tempo_no2", "tempo_hcho",
        "no2_offset_min", "hcho_offset_min",
    ],
    "LOC_VARS": ['latitude', 'longitude', 'solar_sin', 'solar_cos', 'dow_sin', 'dow_cos',
                 'doy_sin', 'doy_cos'],
    "PCL_VARS": ["NO2", "HCHO"],          # proxy tables to load (must match the LAMBDAS keys)
    "EMBEDDINGS": True,
    "TERRAIN": True,

    # ---- fold ----
    "FOLD_TYPE": "SPATIAL",               # "SPATIAL", "TEMPORAL", or "GEOGRAPHIC" (training_loop.py overrides both)
    "FOLD_SEL": 0,                        # held-out fold, 0-9

    # ---- model (tuned) ----
    "MODEL": {"n_freq": 16, "n_scales": 5, "sigma_min": 0.5, "sigma_max": 16.0,
              "length_scale_km": 1000.0, "n_geo": 32,
              "n_hidden": 256, "n_hidden_proxy": 32, "n_layers_enc": 3,
              "n_latent": 32, "n_layers_pred": 2, "dropout": 0.02804101348381169},

    # ---- proxy loss weights (tuned) ----
    "LAMBDAS": {"NO2": 0.12337819994677615, "HCHO": 0.11912147523021008},

    # ---- training (LR, WEIGHT_DECAY and batch sizes tuned) ----
    "TRAIN": {"LR": 0.0015957997815764327, "WEIGHT_DECAY": 7.60427869662195e-05, "BATCH_SIZE": 512, "PROXY_BATCH_SIZE": 4096, "EPOCHS": 200,
              "PATIENCE": 10, "LR_FACTOR": 0.5, "LR_PATIENCE": 3},
}

assert set(CONFIG["PCL_VARS"] or []) == set(CONFIG["LAMBDAS"]), "PCL_VARS and LAMBDAS keys must match"