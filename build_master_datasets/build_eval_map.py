"""
Build the time-varying inputs for one evaluation map: HRRR + TEMPO (+ pass-time offsets),
one row per (time, latitude, longitude), written as a parquet for make_map.py.

The HRRR master defines the box and the period; TEMPO is cut to match.
Statics (AlphaEarth, terrain) are added in make_map.py, as in the data loader.
Every row is kept (left joins); make_map.py drops rows based on the run's own columns.

    python build_eval_map.py --hrrr hrrr_nyc_august_2024
        -> ../master_datasets/map_inputs/nyc_august_2024.parquet
    python build_eval_map.py --hrrr hrrr_la_augsut_2024 --no-tempo      # HRRR only (no D: drive)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

TEMPO_DIR  = r"D:\TEMPO_CONUS\MASTERS"
HRRR_GRIDS = Path("../master_datasets/hrrr_grids")           # the regional HRRR masters
MAP_INPUTS = Path("../master_datasets/map_inputs")           # where the parquets go

HALF_PIXEL = 0.01                                  # TEMPO grid is 0.02 deg

def load_hrrr(path):
    """open the HRRR master, apply the training fixes (ssrd fill -> 0, d2m < 223 -> NaN)"""
    hrrr = xr.open_dataset(path).load()
    hrrr["hrrr_ssrd"] = hrrr["hrrr_ssrd"].where(hrrr["hrrr_ssrd"] > -9000, 0)
    if "hrrr_d2m" in hrrr:                         # not every grid has dew point
        hrrr["hrrr_d2m"] = hrrr["hrrr_d2m"].where(hrrr["hrrr_d2m"] >= 223)

    t0, t1 = hrrr["time"].min().values, hrrr["time"].max().values
    lats, lons = hrrr["latitude"].values, hrrr["longitude"].values
    return hrrr, t0, t1, lats, lons

def tempo_on_grid(tempo, name, lats, lons, t0, t1):
    """one TEMPO product cut to the box/period -> DataFrame with
    time, latitude, longitude, tempo_<name>, <name>_offset_min (time = the hour each pass falls in)"""
    # 1. cut the box and the period (slices padded by half a pixel, so the edge rows are kept)
    tempo = tempo.sel(time=slice(t0, t1),
                      latitude=slice(lats.min() - HALF_PIXEL, lats.max() + HALF_PIXEL),
                      longitude=slice(lons.min() - HALF_PIXEL, lons.max() + HALF_PIXEL))

    # 2. to a DataFrame, drop rows with no retrieval
    df = tempo.to_dataframe().reset_index().dropna(subset=["vertical_column_troposphere"])

    # 3. pass_time -> datetime (drop the garbage ones), floor to the hour, offset in minutes
    df["pass_time"] = pd.to_datetime(df["pass_time"].astype(str), format="ISO8601", errors="coerce")
    df = df[(df["pass_time"] > "2023-01-01") & (df["pass_time"] < "2027-01-01")]
    df["time"] = df["pass_time"].dt.floor("h")
    df[f"{name}_offset_min"] = (df["pass_time"] - df["time"]).dt.total_seconds() / 60

    # 4. keep the first scan per (pixel, hour)
    df = df.sort_values('pass_time').drop_duplicates(subset=['time','latitude','longitude'], keep='first')

    # 5. round the coordinates so they match the HRRR table exactly in the merge
    #    (float64 FIRST: rounding a float32 column keeps float32, and float32 40.01 != float64 40.01)
    df[["latitude", "longitude"]] = df[["latitude", "longitude"]].astype("float64").round(2)

    return df.rename(columns={"vertical_column_troposphere": f"tempo_{name}"})[
        ["time", "latitude", "longitude", f"tempo_{name}", f"{name}_offset_min"]]

def open_tempo():
    """the TEMPO masters (only opened when needed, so --no-tempo works without the D: drive)"""
    no2   = xr.open_zarr(fr"{TEMPO_DIR}\NO2_MASTER.zarr")
    hcho  = xr.open_zarr(fr"{TEMPO_DIR}\HCHO_MASTER.zarr").rename({"vertical_column": "vertical_column_troposphere"})
    o3    = xr.open_zarr(fr"{TEMPO_DIR}\O3_MASTER.zarr").rename({"troposphere_ozone_column": "vertical_column_troposphere"})
    ratio = xr.open_zarr(fr"{TEMPO_DIR}\RATIO_MASTER.zarr")
    return {"no2": no2, "hcho": hcho, "o3": o3, "ratio": ratio}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hrrr", required=True, help="HRRR master in hrrr_grids/, without .nc (e.g. hrrr_nyc_august_2024)")
    parser.add_argument("--out", default=None, help="output parquet (default: map_inputs/<hrrr name minus 'hrrr_'>.parquet)")
    parser.add_argument("--no-tempo", action="store_true", help="HRRR only, skip TEMPO")
    args = parser.parse_args()

    hrrr_file = HRRR_GRIDS / f"{args.hrrr}.nc"
    out_file  = Path(args.out) if args.out else MAP_INPUTS / f"{args.hrrr.removeprefix('hrrr_')}.parquet"

    hrrr, t0, t1, lats, lons = load_hrrr(hrrr_file)
    table = hrrr.to_dataframe().reset_index()
    table[["latitude", "longitude"]] = table[["latitude", "longitude"]].astype("float64").round(2)
    print(f"HRRR {hrrr_file.name}: {len(table):,} rows, {t0} to {t1}")

    TEMPO = {} if args.no_tempo else open_tempo()
    for name, tempo in TEMPO.items():
        print(f"TEMPO {name}")
        df = tempo_on_grid(tempo, name, lats, lons, t0, t1)
        table = table.merge(df, on=['time','latitude','longitude'], how='left')
        print(f"  {table[f'tempo_{name}'].notna().sum():,} of {len(table):,} rows have {name}")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_file, index=False)
    print(f"wrote {out_file} ({len(table):,} rows)")