"""
O3 no-proxy ablation: identical to o3_final except both proxy loss weights are 0.
(The proxy tables still load, but lambda = 0 means they add nothing to the loss or the gradients.)
Run:  python training_loop.py --config o3_noproxy --fold-type SPATIAL   (and GEOGRAPHIC)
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
    "MODEL": {"n_freq": 16, "n_scales": 4, "sigma_min": 0.5, "sigma_max": 16.0,
              "length_scale_km": 1000.0, "n_geo": 32,
              "n_hidden": 256, "n_hidden_proxy": 32, "n_layers_enc": 3,
              "n_latent": 32, "n_layers_pred": 2, "dropout": 0.07612179625541532},

    # ---- proxy loss weights (tuned) ----
    "LAMBDAS": {"NO2": 0.0, "HCHO": 0.0},

    # ---- training (LR, WEIGHT_DECAY and batch sizes tuned) ----
    "TRAIN": {"LR": 0.001368016402316771, "WEIGHT_DECAY": 0.000154107599551236, "BATCH_SIZE": 512, "PROXY_BATCH_SIZE": 4096, "EPOCHS": 200,
              "PATIENCE": 10, "LR_FACTOR": 0.5, "LR_PATIENCE": 3},
}

assert set(CONFIG["PCL_VARS"] or []) == set(CONFIG["LAMBDAS"]), "PCL_VARS and LAMBDAS keys must match"