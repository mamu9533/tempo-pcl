"""
make_map.py: predict a target on every pixel-hour of a map-input parquet, write a NetCDF.

    python make_map.py --run ../model/runs/<run> --inputs inputs_la_<period>
"""
import sys
sys.path.insert(0, "../model")
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr, torch
from model_classes import PCLModel
from data_loader import FIXED_TRANSFORMS

MAP_INPUTS = Path("../master_datasets/map_inputs")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

KEEP = [
    # TEMPO inputs (raw columns)
    "tempo_no2", "tempo_hcho", "tempo_o3",
    # meteorology for diagnostics
    "hrrr_blh",       # boundary-layer depth: dilution, column vs surface
    "hrrr_t2m",       # temperature: O3 production, biogenic VOCs
    "hrrr_ssrd",      # sunlight: photochemistry
    "hrrr_rh",        # humidity: the model's top O3 predictor
    "hrrr_u10", "hrrr_v10",   # winds: transport direction for plume checks
]

UNITS = {                     # written as attrs on the kept variables (used for plot labels)
    "tempo_no2": "molecules cm-2", "tempo_hcho": "molecules cm-2",
    "hrrr_blh": "m", "hrrr_t2m": "K", "hrrr_ssrd": "W m-2", "hrrr_rh": "%",
    "hrrr_u10": "m s-1", "hrrr_v10": "m s-1",
}

def add_time_features(df):
    """Solar hour, day of week, day of year as sin/cos (same formulas as the proxy tables).
    Uses the hour label 'time' (UTC) and the monitor's longitude.
    COPIED VERBATIM from build_site_tables.py -- keep the two identical (move to utils later)."""
    solar_hour = df["time"].dt.hour + df["time"].dt.minute / 60 + df["longitude"] / 15
    df["solar_sin"] = np.sin(2 * np.pi * solar_hour / 24)
    df["solar_cos"] = np.cos(2 * np.pi * solar_hour / 24)

    solar_time = df["time"] + pd.to_timedelta(df["longitude"] / 15, unit="h")
    dow = solar_time.dt.dayofweek
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    doy = df["time"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df

def load_run(run_dir):
    """meta.json + model weights -> (config, meta, model)"""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    meta["run_dir"] = str(run_dir)                     # meta.json doesn't record where it was saved
    config = meta['config']
    obs_cols = meta['obs_cols']
    loc_cols = meta['loc_cols']

    model = PCLModel(obs_cols=obs_cols, loc_cols=loc_cols, proxy_names=config["PCL_VARS"] or [], **config["MODEL"])
    state = torch.load(run_dir / "model.pt", map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    return config, meta, model

def load_inputs(name, meta):
    """map-input parquet -> only the columns this run needs, rows complete for those columns"""
    config = meta['config']

    # only OBS_VARS + the keys are stored in the parquet; the loc columns are built in add_inputs
    columns = config['OBS_VARS'] + ["time", "latitude", "longitude"]
    columns = [col for col in columns if col != "direct"]

    map_table = pd.read_parquet(MAP_INPUTS / f"{name}.parquet", columns=columns)
    # drop rows this run can't predict (as in PCLDataModule.__init__)
    map_table = map_table.dropna()

    return map_table

def add_inputs(table, meta):
    """time features, statics (embeddings, terrain), fixed values (e.g. direct = 1)"""
    config = meta['config']

    # 1. time features: the sin/cos columns in LOC_VARS
    table = add_time_features(table)

    # 2. statics: AlphaEarth by (year, i, j) if config["EMBEDDINGS"], terrain by (i, j) if config["TERRAIN"]
    if config['EMBEDDINGS']:
        embedding_arrays = {2023: None, 2024: None, 2025: None}
        for year in embedding_arrays.keys():
            with xr.open_zarr(rf"../master_datasets/alpha_earth/alphaearth_conus_{year}_0.02.zarr") as ds:
                values = ds.drop_vars("emb_heterogeneity").to_array().values
                embedding_arrays[year] = values
        table['i'] = np.rint((table['latitude'] - 24.01) / 0.02).astype(int)
        table['j'] = np.rint((table['longitude'] - (-124.99)) / 0.02).astype(int)
        table['year'] = table['time'].dt.year
        emb_table = table[['latitude','longitude','year','i','j']].drop_duplicates(['latitude','longitude','year']).reset_index(drop=True)
        embeddings = np.zeros((len(emb_table), 64), dtype=np.float32)
        for year, grid in embedding_arrays.items():  
            rows = (emb_table['year'] == year).values
            embeddings[rows] = grid[:, emb_table.loc[rows, 'i'].values, emb_table.loc[rows, 'j'].values].T

        emb_cols = [f'emb_{b}' for b in range(64)]
        emb_table[emb_cols] = embeddings

        table = table.merge(emb_table[['latitude','longitude','year'] + emb_cols], on=['latitude','longitude','year'], how='left')

        table = table.dropna().reset_index(drop=True)

    if config['TERRAIN']:
        with xr.open_dataset(r"../master_datasets/tempo_terrain_height.nc") as ds:
            embedding_array = ds.to_array().values

        table['i'] = np.rint((table['latitude'] - 24.01) / 0.02).astype(int)
        table['j'] = np.rint((table['longitude'] - (-124.99)) / 0.02).astype(int)
        terrain_table = table[['latitude','longitude','i','j']].drop_duplicates(['latitude','longitude']).reset_index(drop=True) 

        terrain_table['terrain_height'] = embedding_array[0, terrain_table['i'].values, terrain_table['j'].values]

        table = table.merge(terrain_table[['latitude','longitude','terrain_height']], on=['latitude','longitude'], how='left')
        table = table.dropna().reset_index(drop=True)

    # 3. fixed values, e.g. direct = 1 for NO2 runs (only if the run uses it)
    if 'direct' in config['OBS_VARS']: 
        table['direct'] = 1

    return table

def prepare(table, meta):
    """fixed transforms + standardize with the SAVED training stats -> x_obs, x_loc tensors"""

    table_norm = table.copy()

    for col, f in FIXED_TRANSFORMS.items():
        if col in table_norm.columns:
            table_norm[col] = f(table_norm[col])
            
    stats = meta['site_stats']
    for col in [c for c in stats.keys() if c in table_norm.columns]:
        table_norm[col] = (table_norm[col] - stats[col]['mean']) / stats[col]['std']

    x_obs = torch.tensor(table_norm[meta['obs_cols']].values, dtype=torch.float32)
    x_loc = torch.tensor(table_norm[meta['loc_cols']].values, dtype=torch.float32)

    return x_obs, x_loc

@torch.no_grad()
def predict(model, x_obs, x_loc, meta):
    """forward pass in chunks -> ppb"""
    CHUNK = 2**16
    preds = []
    for s in range(0, len(x_obs), CHUNK):
        pred = model.forward(x_obs[s:s + CHUNK].to(device), x_loc[s:s + CHUNK].to(device)).cpu()
        preds.append(pred)
    preds = torch.cat(preds)*meta['site_stats'][meta['config']['TARG_VAR']]['std'] + meta['site_stats'][meta['config']['TARG_VAR']]['mean']

    return preds.numpy()

def table_to_cube(table, preds, meta):
    """put predictions (and the KEEP inputs, raw) back on the (time, lat, lon) grid -> Dataset"""
    keep = [c for c in KEEP if c in table.columns]
    targ = meta['config']['TARG_VAR']

    pred_col = f"{targ}_pred"
    table = table.copy()
    table[pred_col] = preds

    cube = table[["time", "latitude", "longitude"] + keep + [pred_col]]
    cube = cube.set_index(["time", "latitude", "longitude"]).to_xarray()

    # attributes: which model made this, how good it was, units for plot labels
    cube.attrs["description"] = f"PCL predictions of surface {targ} on the TEMPO 0.02 deg grid"
    cube.attrs["run"]         = meta["run_dir"]
    cube.attrs["fold"]        = f"{meta['config']['FOLD_TYPE']} fold {meta['config']['FOLD_SEL']}"
    cube.attrs["val_R2"]      = meta["metrics"]["R2"]
    cube.attrs["val_RMSE"]    = meta["metrics"]["RMSE"]

    cube[pred_col].attrs["units"]     = "ppb"
    cube[pred_col].attrs["long_name"] = f"predicted surface {targ}"
    for col in keep:
        if col in UNITS:
            cube[col].attrs["units"] = UNITS[col]

    return cube

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",    required=True, help="run folder, e.g. ../model/runs/o3_spatial_fold0_<stamp>")
    parser.add_argument("--map", required=True, help="map-input parquet name, e.g. la_map_<period>")
    parser.add_argument("--out",    default=None,  help="output NetCDF (default: outputs/<inputs>__<run>.nc)")
    args = parser.parse_args()

    # 1. model
    config, meta, model = load_run(args.run)

    # 2. inputs: read, add time features / statics / fixed values
    table = load_inputs(args.map, meta)
    table = add_inputs(table, meta)
    print(f"{len(table):,} pixel-hours to predict")

    # 3. predict
    x_obs, x_loc = prepare(table, meta)
    preds = predict(model, x_obs, x_loc, meta)

    # 4. back to a grid, write
    cube = table_to_cube(table, preds, meta)
    out = Path(args.out) if args.out else Path("outputs") / f"{args.map}__{Path(args.run).name}.nc"
    out.parent.mkdir(parents=True, exist_ok=True)
    cube.to_netcdf(out)
    print(f"wrote {out}")