import json
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from data_loader import PCLDataModule
from model_classes import PCLModel

#This function exists so the model won't crash if the proxy tables run out samples; restarts the proxy table from the top
def next_batch(iterators, loaders, name):
    """Next batch from one proxy loader; restart that loader when it runs out."""
    #Next batch from the proxy's iterator
    try:
        batch = next(iterators[name])
    #If iterator runs out of batches, make a new one from the loaders and continue
    except StopIteration:
        iterators[name] = iter(loaders[name])
        batch = next(iterators[name])
    return batch

def train_one_epoch(model, loaders, iterators, optimizer, lambdas):

    #Puts model into training mode (dropout on)
    model.train()

    #Looks up the device the model is on (set in train()), so batches can be sent there
    device = next(model.parameters()).device

    #Loss function, and running loss sums for this epoch (for the log line)
    mse = torch.nn.MSELoss()
    totals = {"site": 0.0, **{name: 0.0 for name in lambdas}}

    #Number of batches, to turn the sums into averages
    n_steps = 0

    for x_obs, x_loc, y, idx in loaders["train"]:

        #Sends site data to device
        x_obs, x_loc, y = x_obs.to(device), x_loc.to(device), y.to(device)

        #Clears gradients left over from the previous batch
        optimizer.zero_grad()

        #Computes loss for site targets (y); starts the total loss
        loss_site = mse(model.forward(x_obs, x_loc), y)
        loss = loss_site

        #Proxy losses
        for name in lambdas:

            #Next batch from this proxy's iterator (restarts it if it runs out)
            px, py = next_batch(iterators, loaders["proxy"], name)

            #Sends proxy data to device
            px, py = px.to(device), py.to(device)

            #Computes proxy loss (location embedding only)
            loss_p = mse(model.forward_proxy(px, name), py)

            #Adds proxy loss to the total, scaled by its lambda
            loss = loss + lambdas[name] * loss_p

            #Adds proxy loss to the running sum
            totals[name] += loss_p.item()

        #Backpropagates: gradient of the total loss with respect to every weight
        loss.backward()

        #Updates the weights using those gradients
        optimizer.step()

        #Adds site loss to the running sum
        totals["site"] += loss_site.item()
        n_steps += 1

    #Average loss per batch for this epoch (k = site/proxy, v / n_steps is avg loss per batch)
    return {k: v / n_steps for k, v in totals.items()}

#Model evaluation; turn gradients off
@torch.no_grad()
def evaluate(model, loader, target_stats):

    #Sets model in eval mode (dropout = OFF)
    model.eval()

    #Same as above
    device = next(model.parameters()).device

    #Evaluation loop
    preds, ys, idxs = [], [], []
    for x_obs, x_loc, y, idx in loader:
        x_obs, x_loc = x_obs.to(device), x_loc.to(device)

        #Brings predictions to CPU so they don't pile up in GPU memory
        pred = model.forward(x_obs, x_loc).cpu()

        #Storage
        preds.append(pred); ys.append(y); idxs.append(idx)

    #Concatenate predictions / targets into tensors (one per batch -> one tensor total)
    preds, ys, idxs = torch.cat(preds), torch.cat(ys), torch.cat(idxs)

    #MSE in standardized units (same scale as training site loss)
    mse = torch.nn.MSELoss()
    val_loss = mse(preds, ys).item()

    #Rescales predictions and targets back into native units
    pred_ppb = preds*target_stats['std'] + target_stats['mean']
    y_ppb    = ys*target_stats['std'] + target_stats['mean']

    #RMSE
    rmse = torch.sqrt(mse(pred_ppb, y_ppb)).item() #item() turns single val tensors into a float

    #R2 = 1 - (sum of squared errors) / (sum of squared deviations from mean)
    r2 = (1 - ((pred_ppb - y_ppb) ** 2).sum() / ((y_ppb - y_ppb.mean()) ** 2).sum()).item()

    #Stores metrics
    metrics = {"val_loss": val_loss, "RMSE": rmse, "R2": r2}
    return metrics, pred_ppb, idxs

def save_checkpoint(path, model, data, config, metrics):
    """Weights + everything needed to use the model later (columns, stats, config, metrics)."""
    #Pathlib object; makes directory
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True) #Creates missing parent folder if necessary, will not raise error otherwise

    #Writes dictionary to model.pt
    torch.save(model.state_dict(), path / "model.pt")

    def to_float(stats):                                          # numpy floats -> plain floats (JSON can't write numpy)
        return {col: {k: float(v) for k, v in s.items()} for col, s in stats.items()}

    #Saves config, stats for transforming data, and metrics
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

    #Building data loaders
    data = PCLDataModule(config) #Pulls data based on config
    data.attach_statics()        #Attaches static features
    data.select_fold()           #Selects fold (temporal or spatial)
    data.fit_and_transform()     #Standardizes data (stats from training sites only)
    loaders = data.dataloaders() #Builds the loaders

    #Builds model
    model = PCLModel(obs_cols=data.obs_cols, loc_cols=data.loc_cols, proxy_names=config["PCL_VARS"] or [], **config["MODEL"])

    #Selects GPU if it exists
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #Sends model to the CPU or GPU
    model.to(device)

    #Builds optimizer (AdamW = Adam with weight decay applied separately; WEIGHT_DECAY pulls weights toward zero each step)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["TRAIN"]["LR"],
                                  weight_decay=config["TRAIN"].get("WEIGHT_DECAY", 0.0))

    #This reduces the learning rate after a given number of epochs without val loss improvement (patience)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=config["TRAIN"]["LR_FACTOR"], patience=config["TRAIN"]["LR_PATIENCE"])

    #Builds proxy iterators
    iterators = {name: iter(loaders['proxy'][name]) for name in loaders['proxy'].keys()}

    #Maximum number of epochs
    max_epochs = config['TRAIN']['EPOCHS']

    #TRAINING LOOP
    counter = 0
    best_val_loss = float("inf")         #Any first val loss beats this
    t_start = time.time()                #Start time of the whole run (for the summary)
    stop_reason = "reached max epochs"   #Overwritten if early stopping triggers
    for epoch in range(max_epochs):

        t0 = time.time()

        #Updates weights over the training set; returns average losses
        avg_losses = train_one_epoch(model, loaders, iterators, optimizer, config['LAMBDAS'] or {})

        #Scores validation sites (val_loss, RMSE, R2); drives the scheduler, checkpoint and early stopping
        metrics, _, _ = evaluate(model, loaders['val'], data.table_train_stats[config['TARG_VAR']])

        #Passes the scheduler the validation loss so it can decide whether to lower the learning rate
        scheduler.step(metrics["val_loss"])

        #Saves checkpoint (and remembers best epoch/metrics for the summary) when val loss improves; otherwise counts toward early stopping
        improved = metrics['val_loss'] < best_val_loss
        if improved:
            best_val_loss = metrics['val_loss']
            best_metrics, best_epoch = metrics, epoch + 1
            save_checkpoint(run_dir, model, data, config, metrics)
            counter = 0
        else:
            counter += 1

        #Prints epoch results ("* best" marks epochs that improved)
        proxy_str = "".join(f" | {name} {avg_losses[name]:.4f}" for name in (config["LAMBDAS"] or {}))
        print(f"epoch {epoch + 1:>3} | train site {avg_losses['site']:.4f}{proxy_str} | "
              f"val loss {metrics['val_loss']:.4f} | RMSE {metrics['RMSE']:.2f} ppb | R2 {metrics['R2']:.3f} | "
              f"lr {optimizer.param_groups[0]['lr']:.1e} | {time.time() - t0:.0f} s"
              + ("  * best" if improved else ""))

        #Early stopping after PATIENCE epochs without val loss improvement
        if counter == config['TRAIN']['PATIENCE']:
            stop_reason = f"early stopping (no improvement for {counter} epochs)"
            break

    #Reload the best checkpoint (the weights at the end of the loop are up to PATIENCE epochs past the best)
    model.load_state_dict(torch.load(Path(run_dir) / "model.pt", map_location=device))

    #Score the test fold once, with the best weights; these are the reported numbers
    test_metrics = None
    if loaders['test'] is not None:
        test_metrics, test_pred, test_idx = evaluate(model, loaders['test'], data.table_train_stats[config['TARG_VAR']])
        save_checkpoint(run_dir, model, data, config, {"val": best_metrics, "test": test_metrics})

        #Test predictions per row (site, time, observed and predicted ppb), for pooled R2 and maps
        #(the test loader shuffles, so test_idx puts each prediction back on its row)
        stats = data.table_train_stats[config['TARG_VAR']]
        rows  = data.table_test.iloc[test_idx.numpy()]
        pd.DataFrame({
            "site":      rows["site"].values,
            "time":      rows["time"].values,
            "latitude":  rows["latitude"].values,
            "longitude": rows["longitude"].values,
            "obs_ppb":   rows[config['TARG_VAR']].values * stats['std'] + stats['mean'],
            "pred_ppb":  test_pred.numpy().ravel(),
        }).to_parquet(Path(run_dir) / "test_predictions.parquet", index=False)

    #Final summary (val = best epoch, i.e. the saved checkpoint; test = that checkpoint scored once)
    test_str = (f"test loss / RMSE / R2:  {test_metrics['val_loss']:.4f} / {test_metrics['RMSE']:.2f} ppb / {test_metrics['R2']:.3f}\n"
                if test_metrics is not None else "")
    print(f"\n{'=' * 60}\n"
          f"run:        {run_dir}\n"
          f"stopped:    epoch {epoch + 1}, {stop_reason}\n"
          f"best epoch: {best_epoch}\n"
          f"val  loss / RMSE / R2:  {best_val_loss:.4f} / {best_metrics['RMSE']:.2f} ppb / {best_metrics['R2']:.3f}\n"
          + test_str +
          f"time:       {(time.time() - t_start) / 60:.1f} min\n"
          f"{'=' * 60}")

    #Test metrics (None if there is no test fold)
    return {"val": best_metrics, "test":test_metrics}

#Only runs when called from the command line (not when imported)
if __name__ == "__main__":
    import argparse
    import importlib

    #Command line options: which config to use, and where to save the run
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="test_config", help="config module name in configs/, e.g. no2_direct")
    parser.add_argument("--run-dir", default=None, help="output folder (default: auto-named under runs/)")
    args = parser.parse_args()

    #Imports configs/<name>.py by its name as a string, then pulls out CONFIG
    CONFIG = importlib.import_module(f"configs.{args.config}").CONFIG
    train(CONFIG, run_dir=args.run_dir)
