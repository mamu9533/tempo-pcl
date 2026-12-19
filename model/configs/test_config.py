"""
Test configuration: small and fast, for checking that the pipeline runs end to end.
Used by the name-guard tests in data_loader.py and model.py, and for short trial training runs.
Copy this file to make a config for a real run (e.g. configs/no2_spatial_fold0.py).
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
    "FOLD_TYPE": "SPATIAL",               # "SPATIAL", "TEMPORAL", or "NONE"
    "FOLD_SEL": 0,                        # held-out fold, 0-9

    # ---- model ----
    # location encoder (GeoCLIP-style): Equal Earth -> / length_scale_km -> multi-scale RFF
    # -> one branch per scale, summed. Wavelength ~ length_scale_km / sigma:
    # sigma 0.5 -> ~2000 km, sigma 32 -> ~30 km (4 scales: ~2000, 500, 125, 30 km)
    "MODEL": {"n_freq": 32, "n_scales": 4, "sigma_min": 0.5, "sigma_max": 32.0,
              "length_scale_km": 1000.0, "n_geo": 64,
              "n_hidden": 128, "n_hidden_proxy": 32, "n_layers_enc": 3,
              "n_latent": 64, "n_layers_pred": 2, "dropout": 0.1},

    # ---- proxy loss weights ----
    "LAMBDAS": {"NO2": 0.5, "HCHO": 0.5},

    # ---- training (small, for a quick check) ----
    "TRAIN": {"LR": 1e-3, "BATCH_SIZE": 1024, "PROXY_BATCH_SIZE": 4096, "EPOCHS": 200,
              "PATIENCE": 10, "LR_FACTOR": 0.5, "LR_PATIENCE": 3},
}

assert set(CONFIG["PCL_VARS"] or []) == set(CONFIG["LAMBDAS"]), "PCL_VARS and LAMBDAS keys must match"