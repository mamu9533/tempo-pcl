"""
Hyperparameter tuning with Optuna, ranked on validation loss

Each trial samples nearly every model and training setting, trains the tuning fold(s) (SPATIAL,
25 km clusters), and returns the mean best validation loss across them. Several Slurm jobs can run
this at once: they share one results file (tuning/<config>.journal) and add trials to the same study.

    python -u tuning.py --config o3_base  --n-trials 10                 # one tuning fold (fold 0)
    python -u tuning.py --config no2_base --n-trials 10 --folds 0,3,6   # average over 3 folds

When a job finishes it writes the best settings so far to tuning/<config>_best.json.
"""
import argparse
import copy
import importlib
import json
import os

import numpy as np
import optuna

from training import train


def make_objective(base_config, folds, name):
    def objective(trial):
        config = copy.deepcopy(base_config)
        config["FOLD_TYPE"] = "SPATIAL"

        #Settings to search (names match the config keys they set)
        #Proxy weights: one per proxy, so the study shows whether each proxy is worth its weight
        config["LAMBDAS"] = {proxy: trial.suggest_float(f"lambda_{proxy}", 0.05, 2.0, log=True)
                             for proxy in config["LAMBDAS"]}

        #Location encoder (Fourier features; length_scale_km stays fixed, sigma_min/max set the wavelengths)
        m = config["MODEL"]
        m["n_freq"]         = trial.suggest_categorical("n_freq", [16, 32, 64])
        m["n_scales"]       = trial.suggest_int("n_scales", 2, 5)
        m["sigma_min"]      = trial.suggest_categorical("sigma_min", [0.25, 0.5, 1.0])
        m["sigma_max"]      = trial.suggest_categorical("sigma_max", [16.0, 32.0, 64.0])
        m["n_geo"]          = trial.suggest_categorical("n_geo", [32, 64, 128])

        #Network size and regularization
        m["n_hidden"]       = trial.suggest_categorical("n_hidden", [64, 128, 256])
        m["n_hidden_proxy"] = trial.suggest_categorical("n_hidden_proxy", [16, 32, 64])
        m["n_layers_enc"]   = trial.suggest_int("n_layers_enc", 2, 4)
        m["n_latent"]       = trial.suggest_categorical("n_latent", [32, 64, 128])
        m["n_layers_pred"]  = trial.suggest_int("n_layers_pred", 1, 3)
        m["dropout"]        = trial.suggest_float("dropout", 0.0, 0.3)

        #Optimization (PATIENCE, LR_FACTOR and LR_PATIENCE stay fixed: they control training length, not the model)
        t = config["TRAIN"]
        t["LR"]               = trial.suggest_float("LR", 3e-4, 3e-3, log=True)
        t["WEIGHT_DECAY"]     = trial.suggest_float("WEIGHT_DECAY", 1e-6, 1e-2, log=True)
        t["BATCH_SIZE"]       = trial.suggest_categorical("BATCH_SIZE", [512, 1024, 2048])
        t["PROXY_BATCH_SIZE"] = trial.suggest_categorical("PROXY_BATCH_SIZE", [2048, 4096, 8192])

        #Train each tuning fold; score = mean of the best validation losses
        losses = []
        for fold in folds:
            config["FOLD_SEL"] = fold
            run_dir = f"tuning/runs/{name}/trial{trial.number}/fold{fold}"
            losses.append(train(config, run_dir=run_dir)["val"]["val_loss"])
        return float(np.mean(losses))
    return objective

def journal_storage(path):
    """Shared results file that several jobs can write to at once (works across Optuna versions)."""
    try:
        from optuna.storages.journal import JournalFileBackend          #Optuna >= 4.0
        return optuna.storages.JournalStorage(JournalFileBackend(path))
    except ImportError:
        return optuna.storages.JournalStorage(optuna.storages.JournalFileStorage(path))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="config module name in configs/, e.g. o3_base")
    parser.add_argument("--n-trials", type=int, default=10, help="trials for THIS job (several jobs add up)")
    parser.add_argument("--folds", default="0", help="tuning fold(s), comma-separated, e.g. 0 or 0,3,6")
    args = parser.parse_args()

    base_config = importlib.import_module(f"configs.{args.config}").CONFIG
    folds = [int(f) for f in args.folds.split(",")]

    os.makedirs("tuning", exist_ok=True)
    study = optuna.create_study(study_name=f"tune_{args.config}",
                                storage=journal_storage(f"tuning/{args.config}.journal"),
                                direction="minimize",
                                load_if_exists=True)
    study.optimize(make_objective(base_config, folds, args.config), n_trials=args.n_trials)

    #Best settings so far (rewritten by every job that finishes, so the last one has the final answer)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    best = {"config": args.config, "folds": folds, "best_val_loss": study.best_value,
            "params": study.best_params, "trials_complete": len(done), "trials_total": len(study.trials)}
    with open(f"tuning/{args.config}_best.json", "w") as f:
        json.dump(best, f, indent=2)
    print(json.dumps(best, indent=2))