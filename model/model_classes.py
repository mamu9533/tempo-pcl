import torch
import torch.nn as nn
import math

class EqualEarth(nn.Module):
    """Equal Earth projection (Savric et al. 2018): lat/lon in degrees -> x, y in km."""
    A1, A2, A3, A4 = 1.340264, -0.081106, 0.000893, 0.003796

    def forward(self, lat_deg, lon_deg):
        lon = torch.deg2rad(lon_deg)
        lat = torch.deg2rad(lat_deg)
        theta = torch.asin((math.sqrt(3.0) / 2.0) * torch.sin(lat))
        t2 = theta * theta
        denom = 3.0 * (9.0 * self.A4 * t2**4 + 7.0 * self.A3 * t2**3 + 3.0 * self.A2 * t2 + self.A1)
        x = 2.0 * math.sqrt(3.0) * lon * torch.cos(theta) / denom
        y = self.A4 * theta**9 + self.A3 * theta**7 + self.A2 * theta**3 + self.A1 * theta
        return torch.stack([x, y], dim=1) * 6371.0          # Earth radius -> km

class MultiScaleRFF(nn.Module):
    """Random Fourier features at n_scales log-spaced bandwidths (fixed buffers, not learned)."""
    def __init__(self, n_scales, sigma_min, sigma_max, n_freq, seed=0):
        super().__init__()
        self.n_scales = n_scales
        g = torch.Generator().manual_seed(seed)
        ratio = 1.0 if n_scales == 1 else (sigma_max / sigma_min) ** (1.0 / (n_scales - 1))
        for s in range(n_scales):
            sigma = sigma_min*ratio**s
            B = torch.randn(2, n_freq, generator=g)*sigma                                   # (2, n_freq): Gaussian, width sigma
            self.register_buffer(f"B{s}", B)

    def forward(self, xy):
        """xy: (batch, 2), already in units of length_scale -> list of n_scales tensors (batch, 2 * n_freq)"""
        feats = []
        for s in range(self.n_scales):
            B = getattr(self, f"B{s}")
            proj = (2*math.pi*xy)@B
            feats.append(torch.cat([torch.sin(proj), torch.cos(proj)], dim=1))
        return feats

class MLP(nn.Module):
    def __init__(self, n_in, n_out, n_layers, n_hidden, dropout):
        """Small stack of Linear + SiLU layers (reused by every encoder and head)."""
        super().__init__()
        layers, d, = [], n_in
        for _ in range(max(1, n_layers)):
            layers += [nn.Linear(d, n_hidden), nn.LayerNorm(n_hidden), nn.SiLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = n_hidden
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class PCLModel(nn.Module):
    def __init__(self, obs_cols, loc_cols, proxy_names: list, n_freq, n_hidden, n_hidden_proxy, n_layers_enc, n_latent, n_layers_pred, dropout, n_scales, sigma_min, sigma_max, length_scale_km, n_geo):
        """Build the Fourier features, both encoders, the O3 head, and one head per proxy."""
        super().__init__()
        n_obs = len(obs_cols)
        
        self.proj = EqualEarth()
        self.length_scale_km = length_scale_km
        self.rff = MultiScaleRFF(n_scales, sigma_min, sigma_max, n_freq)
        self.geo_branches = nn.ModuleList([MLP(2 * n_freq, n_geo, n_layers=2, n_hidden=n_hidden, dropout=dropout) for _ in range(n_scales)])

        n_loc = (len(loc_cols) - 2) + n_geo    

        self.proxy_names = proxy_names
        self.latlon_idx = [loc_cols.index('latitude'), loc_cols.index('longitude')]
        self.other_idxs = [loc_cols.index(col) for col in loc_cols if col not in ['latitude','longitude']]

        self.e_obs = MLP(n_in=n_obs, n_out=n_latent, n_layers=n_layers_enc, n_hidden=n_hidden, dropout=dropout)
        self.e_loc = MLP(n_in=n_loc, n_out=n_latent, n_layers=n_layers_enc, n_hidden=n_hidden, dropout=dropout)
        self.pred  = MLP(n_in=n_latent*2, n_out=1, n_layers=n_layers_pred, n_hidden=n_hidden, dropout=dropout)
        self.proxy = nn.ModuleDict()
        for p in self.proxy_names:
            self.proxy[p] = MLP(n_in=n_latent, n_out=1, n_layers=1, n_hidden=n_hidden_proxy, dropout=dropout)
    
    def embed_loc(self, x_loc):
        lat = x_loc[:, self.latlon_idx[0]]
        lon = x_loc[:, self.latlon_idx[1]]

        # 1. degrees -> km (equal-area), then into units of the length scale
        xy = self.proj(lat, lon) / self.length_scale_km

        # 2. one feature tensor per scale -> each through its own branch -> add them up
        geo = 0
        for feats, branch in zip(self.rff(xy), self.geo_branches):
            geo = geo + branch(feats)

        # 3. same as before: the geo embedding next to everything else, into the location encoder
        x = torch.cat([geo, x_loc[:, self.other_idxs]], dim=1)
        return self.e_loc(x)

    def forward(self, x_obs, x_loc):
        """Site rows: h_obs + h_loc -> predicted target (standardized)."""
        obs_emb = self.e_obs(x_obs)
        loc_emb = self.embed_loc(x_loc)
        tot_emb = torch.cat([obs_emb, loc_emb], dim=1)

        return self.pred(tot_emb).squeeze(1)

    def forward_proxy(self, x_loc, name):
        """Proxy rows: h_loc only -> predicted proxy (standardized)."""
        loc_emb = self.embed_loc(x_loc)
        return self.proxy[name].forward(loc_emb).squeeze(1)

if __name__ == "__main__":
    from configs.test_config import CONFIG

    # column lists built the same way PCLDataModule builds them
    obs_cols = list(CONFIG["OBS_VARS"])
    loc_cols = list(CONFIG["LOC_VARS"])
    if CONFIG["EMBEDDINGS"]:
        loc_cols += [f"emb_{i}" for i in range(64)]
    if CONFIG["TERRAIN"]:
        loc_cols += ["terrain_height"]
    proxy_names = CONFIG["PCL_VARS"] or []

    model = PCLModel(obs_cols=obs_cols, loc_cols=loc_cols, proxy_names=proxy_names, **CONFIG["MODEL"])
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    # random inputs with realistic lat/lon
    B = 256
    x_obs = torch.randn(B, len(obs_cols))
    x_loc = torch.randn(B, len(loc_cols))
    x_loc[:, loc_cols.index("latitude")]  = torch.empty(B).uniform_(24, 50)
    x_loc[:, loc_cols.index("longitude")] = torch.empty(B).uniform_(-125, -66.5)

    # forward passes
    pred = model.forward(x_obs, x_loc)
    print(f"site prediction: {tuple(pred.shape)}  (expected ({B},))")
    loss = (pred ** 2).mean()
    for name in proxy_names:
        p = model.forward_proxy(x_loc, name)
        print(f"proxy {name}: {tuple(p.shape)}  (expected ({B},))")
        loss = loss + (p ** 2).mean()

    # every weight should receive a gradient
    loss.backward()
    no_grad = [n for n, p in model.named_parameters() if p.grad is None]
    print("parameters without gradients:", no_grad if no_grad else "none")

    # dropout off -> identical predictions on repeat
    model.eval()
    with torch.no_grad():
        same = torch.allclose(model.forward(x_obs, x_loc), model.forward(x_obs, x_loc))
    print("eval mode deterministic:", same)