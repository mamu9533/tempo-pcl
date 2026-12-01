import json
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import torch

from data_loader import PCLDataModule
from model_classes import PCLModel

def next_batch(iterators, loaders, name):
    """Next batch from one proxy loader; restart that loader when it runs out."""
    try:
        batch = next(iterators[name])
    except StopIteration:
        iterators[name] = iter(loaders[name])
        batch = next(iterators[name])
    return batch

def train_one_epoch(model, loaders, iterators, optimizer, lambdas):
    model.train()
    device = next(model.parameters()).device
    mse = torch.nn.MSELoss()
    totals = {"site": 0.0, **{name: 0.0 for name in lambdas}}
    n_steps = 0

    for x_obs, x_loc, y, idx in loaders["train"]:
        x_obs, x_loc, y = x_obs.to(device), x_loc.to(device), y.to(device)
        optimizer.zero_grad()

        loss_site = mse(model.forward(x_obs, x_loc), y)
        loss = loss_site

        for name in lambdas:
            px, py = next_batch(iterators, loaders["proxy"], name)
            px, py = px.to(device), py.to(device)
            loss_p = mse(model.forward_proxy(px, name), py)
            loss = loss + lambdas[name] * loss_p
            totals[name] += loss_p.item()

        loss.backward()
        optimizer.step()

        totals["site"] += loss_site.item()
        n_steps += 1

    return {k: v / n_steps for k, v in totals.items()}

@torch.no_grad()
def evaluate(model, loader, target_stats):
    model.eval()
    device = next(model.parameters()).device

    preds, ys, idxs = [], [], []
    for x_obs, x_loc, y, idx in loader:
        x_obs, x_loc = x_obs.to(device), x_loc.to(device)
        pred = model.forward(x_obs, x_loc).cpu()
        preds.append(pred); ys.append(y); idxs.append(idx)

    preds, ys, idxs = torch.cat(preds), torch.cat(ys), torch.cat(idxs)

    mse = torch.nn.MSELoss()
    val_loss = mse(preds, ys).item()

    pred_ppb = preds*target_stats['std'] + target_stats['mean']
    y_ppb    = ys*target_stats['std'] + target_stats['mean']

    rmse = torch.sqrt(mse(pred_ppb, y_ppb)).item()
    r2 = (1 - ((pred_ppb - y_ppb) ** 2).sum() / ((y_ppb - y_ppb.mean()) ** 2).sum()).item()

    metrics = {"val_loss": val_loss, "RMSE": rmse, "R2": r2}
    return metrics, pred_ppb, idxs

def save_checkpoint(path, model, data, config, metrics):
    """Weights + everything needed to use the model later (columns, stats, config, metrics)."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), path / "model.pt")

    def to_float(stats):                                          # numpy floats -> plain floats (JSON can't write numpy)
        return {col: {k: float(v) for k, v in s.items()} for col, s in stats.items()}

    meta = {
        "config":      config,
        "obs_cols":    data.obs_cols,
        "loc_cols":    data.loc_cols,
        "site_stats":  to_float(data.table_train_stats),
        "proxy_stats": {name: to_float(s) for name, s in (getattr(data, "proxy_table_stats", None) or {}).items()},
        "metrics":     metrics,
    }
    with open(path / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

def train(config, run_dir=None):
    if run_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M")
        run_dir = f"runs/{config['TARG_VAR'].lower()}_{config['FOLD_TYPE'].lower()}_fold{config['FOLD_SEL']}_{stamp}"

    data = PCLDataModule(config)
    data.attach_statics()
    data.select_fold()
    data.fit_and_transform()
    loaders = data.dataloaders()

    model = PCLModel(obs_cols=data.obs_cols, loc_cols=data.loc_cols, proxy_names=config["PCL_VARS"] or [], **config["MODEL"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["TRAIN"]["LR"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=config["TRAIN"]["LR_FACTOR"], patience=config["TRAIN"]["LR_PATIENCE"])

    iterators = {name: iter(loaders['proxy'][name]) for name in loaders['proxy'].keys()}

    max_epochs = config['TRAIN']['EPOCHS']

    counter = 0
    t_start = time.time()
    stop_reason = "reached max epochs"
    for epoch in range(max_epochs):
        t0 = time.time()
        avg_losses = train_one_epoch(model, loaders, iterators, optimizer, config['LAMBDAS'] or {})

        metrics, _, _ = evaluate(model, loaders['test'], data.table_train_stats[config['TARG_VAR']])
        scheduler.step(metrics["val_loss"])

        improved = epoch == 0 or metrics['val_loss'] < best_val_loss
        if improved:
            best_val_loss = metrics['val_loss']
            best_metrics, best_epoch = metrics, epoch + 1
            save_checkpoint(run_dir, model, data, config, metrics)
            counter = 0
        else:
            counter += 1

        proxy_str = "".join(f" | {name} {avg_losses[name]:.4f}" for name in (config["LAMBDAS"] or {}))
        print(f"epoch {epoch + 1:>3} | train site {avg_losses['site']:.4f}{proxy_str} | "
              f"val loss {metrics['val_loss']:.4f} | RMSE {metrics['RMSE']:.2f} ppb | R2 {metrics['R2']:.3f} | "
              f"lr {optimizer.param_groups[0]['lr']:.1e} | {time.time() - t0:.0f} s"
              + ("  * best" if improved else ""))

        if counter == config['TRAIN']['PATIENCE']:
            stop_reason = f"early stopping (no improvement for {counter} epochs)"
            break

    print(f"\n{'=' * 60}\n"
          f"run:        {run_dir}\n"
          f"stopped:    epoch {epoch + 1}, {stop_reason}\n"
          f"best epoch: {best_epoch}\n"
          f"val loss:   {best_val_loss:.4f}\n"
          f"RMSE:       {best_metrics['RMSE']:.2f} ppb\n"
          f"R2:         {best_metrics['R2']:.3f}\n"
          f"time:       {(time.time() - t_start) / 60:.1f} min\n"
          f"{'=' * 60}")

    return best_val_loss

if __name__ == "__main__":
    import argparse
    import importlib

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="test_config", help="config module name in configs/, e.g. no2_direct")
    parser.add_argument("--run-dir", default=None, help="output folder (default: auto-named under runs/)")
    args = parser.parse_args()

    CONFIG = importlib.import_module(f"configs.{args.config}").CONFIG
    train(CONFIG, run_dir=args.run_dir)