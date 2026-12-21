if __name__ == "__main__":
    import argparse
    import copy
    import importlib
    import os

    import pandas as pd

    from training import train

    #Command line options: which config to use, which fold type, and where to save the runs
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="test_config", help="config module name in configs/, e.g. ozone_config")
    parser.add_argument("--fold-type", default="SPATIAL", choices=["SPATIAL", "GEOGRAPHIC", "TEMPORAL"], help="SPATIAL or TEMPORAL")
    parser.add_argument("--run-dir", default=None, help="output folder; each fold gets a fold<k> subfolder (default: auto-named under runs/)")
    parser.add_argument("--fold", type=int, default=None, help="run one fold (0-9); default runs all 10 in sequence")
    args = parser.parse_args()

    #Imports configs/<name>.py by its name as a string, then pulls out CONFIG
    CONFIG = importlib.import_module(f"configs.{args.config}").CONFIG

    #Results file (rewritten after every fold, so a crash keeps the finished folds)
    os.makedirs("fold_results", exist_ok=True)
    out = f"fold_results/{args.config}_{args.fold_type}.csv"

    rows = []
    folds = [args.fold] if args.fold is not None else range(10)
    for i in folds:
        #Independent copy of the config for this fold (deepcopy so nested dicts aren't shared)
        config_copy = copy.deepcopy(CONFIG)
        config_copy['FOLD_SEL'] = i
        config_copy['FOLD_TYPE'] = args.fold_type

        #One output folder per fold, so checkpoints don't overwrite each other
        run_dir = f"{args.run_dir or f'runs/{args.config}_{args.fold_type}'}/fold{i}"

        #Train on this fold; returns the test metrics of the best checkpoint
        metrics = train(config_copy, run_dir=run_dir)["test"]

        #evaluate() calls its MSE 'val_loss' for any loader; here it is the test MSE
        rows.append({"fold": i, "test_loss": metrics['val_loss'], "rmse": metrics['RMSE'], "r2": metrics['R2']})
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"\nfold {i} done -> {out}\n")
