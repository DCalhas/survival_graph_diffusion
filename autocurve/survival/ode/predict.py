"""Prediction with a fitted rate-map ODE: survival curves, regional forecasts, external cohorts, checkpoints and dopri5 simulation."""
import numpy as np

import torch

import torch.nn.functional as F

from torchdiffeq import odeint

from autocurve.survival.ode.models import RateMapODE, M_CLAMP
from autocurve.survival.ode.train import CFG, batch
from autocurve.survival.ode.graph import graph_W, laplacian

RTOL, ATOL=1e-5, 1e-6

def _rk4(m, c0, a0, z, t_grid):
	return m.solve(c0, a0, z, torch.zeros(len(c0), 0), t_grid, method="rk4", options={"step_size": CFG["step"]})

@torch.no_grad()
def ode_predict(m, P, te, Zte, Cte, grid, pop_slope):
	"""Test survival curves on grid (n_grid x n_test) and per-participant forecast errors at follow-up visits (tau, amyloid, log volume
	ratio) for the model, persistence and the training population slope."""
	b=batch(P, te, grid, Zte, Cte)
	Y=m.solve(b["c0"], b["a0"], b["z"], b["x"], b["t_grid"], method="rk4", options={"step_size": CFG["step"]})
	R=m.R
	g=b["t_grid"].numpy()
	k=np.searchsorted(g, np.round(grid / CFG["round_t"]) * CFG["round_t"] - 1e-9)
	S=torch.exp(-Y[k, :, 3 * R + 1]).numpy()
	rows=[]
	for bi, i in enumerate(te):
		p=P[i]
		for mod, (kt, kv, sl, y0) in {"tau": ("t_tau", "tau", slice(0, R), p["tau0"]), "amy": ("t_amy", "amy", slice(R, 2 * R), p["amy0"]),
				"vol": ("t_tau", "vol", slice(2 * R, 3 * R), np.zeros(R))}.items():
			for v, t in enumerate(p[kt]):
				kk=int(np.argmin(np.abs(g - t)))
				y=np.asarray(p[kv][v])
				ok=np.isfinite(y)
				if(not ok.any()):
					continue
				yh=Y[kk, bi, sl].numpy()
				yh=np.maximum(yh, 0.) if mod!="vol" else yh
				yp=y0 + pop_slope[mod] * t
				yp=np.maximum(yp, 0.) if mod!="vol" else yp
				rows.append(dict(rid=p["RID"], mod=mod, t=float(t), model=float(np.abs(yh - y)[ok].mean()),
					persistence=float(np.abs(y0 - y)[ok].mean()), pop_slope=float(np.abs(yp - y)[ok].mean())))
	return S, rows

@torch.no_grad()
def regional_forecasts(m, P, te, Zte, Cte, slopes):
	"""Per test follow-up visit: rid, modality, t and per-region observed / model / persistence / population-slope values."""
	b=batch(P, te, [], Zte, Cte)
	Y=m.solve(b["c0"], b["a0"], b["z"], b["x"], b["t_grid"], method="rk4", options={"step_size": CFG["step"]}).numpy()
	g, R=b["t_grid"].numpy(), m.R
	rows={k: [] for k in ["rid", "mod", "t", "obs", "model", "persistence", "pop_slope"]}
	for bi, i in enumerate(te):
		p=P[i]
		for mod, (kt, kv, sl, y0) in {"tau": ("t_tau", "tau", slice(0, R), p["tau0"]), "amy": ("t_amy", "amy", slice(R, 2 * R), p["amy0"]),
				"vol": ("t_tau", "vol", slice(2 * R, 3 * R), np.zeros(R))}.items():
			for v, t in enumerate(p[kt]):
				k=int(np.argmin(np.abs(g - t)))
				yh=Y[k, bi, sl]
				yp=y0 + slopes[mod] * t
				if(mod!="vol"):
					yh, yp=np.maximum(yh, 0.), np.maximum(yp, 0.)
				for key, val in [("rid", p["RID"]), ("mod", mod), ("t", float(t)), ("obs", np.asarray(p[kv][v], float)), ("model", yh),
						("persistence", np.asarray(y0, float)), ("pop_slope", yp)]:
					rows[key].append(val)
	return {k: np.array(v) for k, v in rows.items()}

@torch.no_grad()
def predict_external(m, Pn, Z, C, grid, slopes, id_key="NACCID"):
	"""Survival curves on grid and per-participant forecast errors for an external cohort whose volumes are relative to its own landmark
	MRI at t_m0 (t_vol: MRI times)."""
	R=m.R
	ts=list(grid)
	for p in Pn:
		ts+=list(p["t_tau"]) + list(p["t_amy"]) + list(p["t_vol"]) + [p["L"]] + ([p["R"]] if p["event"] else [])
		ts+=[p["t_m0"]] if np.isfinite(p["t_m0"]) and p["t_m0"]>0 else []
	g=np.unique(np.round(np.r_[0., ts] / CFG["round_t"]) * CFG["round_t"])
	c0=torch.tensor(np.stack([p["tau0"] for p in Pn]), dtype=torch.float32)
	a0=torch.tensor(np.stack([p["amy0"] for p in Pn]), dtype=torch.float32)
	Y=m.solve(c0, a0, torch.tensor(Z, dtype=torch.float32), torch.tensor(C, dtype=torch.float32), torch.tensor(g, dtype=torch.float32),
		method="rk4", options={"step_size": CFG["step"]}).numpy()
	k=[int(np.argmin(np.abs(g - t))) for t in grid]
	S=np.exp(-Y[k, :, 3 * R + 1])
	y0=torch.tensor(Y[0], dtype=torch.float32)
	du0=m(torch.tensor(0.), y0)[:, 2 * R:3 * R].numpy()#du/dt at the landmark (back-extrapolation for MRIs before it)
	rows=[]
	for j, p in enumerate(Pn):
		for mod, (kt, kv, sl, y0) in {"tau": ("t_tau", "tau", slice(0, R), p["tau0"]), "amy": ("t_amy", "amy", slice(R, 2 * R), p["amy0"]),
				"vol": ("t_vol", "vol", slice(2 * R, 3 * R), np.zeros(R))}.items():
			for v, t in enumerate(p[kt]):
				y=np.asarray(p[kv][v], float)
				ok=np.isfinite(y)
				if(not ok.any()):
					continue
				yh=Y[int(np.argmin(np.abs(g - t))), j, sl]
				yp=y0 + slopes[mod] * t
				if(mod=="vol"):
					tm=p["t_m0"]
					u_ref=Y[int(np.argmin(np.abs(g - tm))), j, sl] if tm>=0 else du0[j] * tm
					yh=yh - u_ref
					yp=slopes[mod] * (t - tm)
				else:
					yh, yp=np.maximum(yh, 0.), np.maximum(yp, 0.)
				rows.append(dict(id=p[id_key], mod=mod, t=float(t), model=float(np.abs(yh - y)[ok].mean()),
					persistence=float(np.abs(y0 - y)[ok].mean()), pop_slope=float(np.abs(yp - y)[ok].mean())))
	return S, rows

def save_model(path, m, K, ref, pen, xs, d_e, law, graph, arm_opts, eta_bar=True):
	"""Checkpoint with everything load_model needs to rebuild the model."""
	ck={"state_dict": m.state_dict(), "K": K, "ref": ref, "ridge_pen": pen, "x_scale": xs, "d_e": d_e}
	if(eta_bar):
		ck["eta_bar"]=float(m.eta_bar)
	ck.update({"r_scale": m.r_scale.tolist() if m.slope else None, "rhead": m.rhead, "law": law, "graph": graph, "dmode": arm_opts["dmode"],
		"re": arm_opts["re"], "gmode": arm_opts["gmode"]})
	torch.save(ck, path)

def load_model(path, W, nodes, sc_path=None):
	"""Rebuild a fitted RateMapODE from a checkpoint and the cohort's base graph (W, nodes). Returns (model, checkpoint)."""
	ck=torch.load(path, weights_only=False)
	Lap=laplacian(graph_W(W, [str(n) for n in nodes], ck.get("graph", "surface"), sc_path))
	m=RateMapODE(Lap, ck["K"][0], ck["K"][1], ck["d_e"], ck["x_scale"], fb=False, r_scale=ck.get("r_scale"), rhead=ck.get("rhead", False),
		law=ck.get("law", "linear"), dmode=ck.get("dmode"), gmode=ck.get("gmode"))
	m.load_state_dict(ck["state_dict"])
	m.eval()
	return m, ck

def simulate(m, Pn, idx, E, grid, method="dopri5", theta=None):
	"""Solve the fitted model for participants idx from their landmark state on grid (adaptive dopri5 by default, rtol 1e-5, atol 1e-6).
	theta: optional (B, 2) participant log-rate offsets (tau growth, atrophy). Returns (T, B, 3R + 2)."""
	c0=torch.tensor(np.stack([Pn[i]["tau0"] for i in idx]), dtype=torch.float32)
	a0=torch.tensor(np.stack([Pn[i]["amy0"] for i in idx]), dtype=torch.float32)
	z=torch.tensor(E[idx], dtype=torch.float32)
	B=len(idx)
	m._m=m.rate_maps(z) + (theta[:, :, None] if theta is not None else 0.)
	m._dr=None
	y0=torch.cat([c0, a0, torch.zeros(B, m.R), m.head.bias.expand(B)[:, None], torch.zeros(B, 1)], 1)
	g=torch.tensor(grid, dtype=torch.float32)
	if(method=="rk4"):
		return odeint(m, y0, g, method="rk4", options={"step_size": CFG["step"]})
	return odeint(m, y0, g, method=method, rtol=RTOL, atol=ATOL)

def params(m):
	"""Fitted parameters as a JSON-serialisable dict."""
	out={n: float(m.p(n)) for n in m.raw}
	if(getattr(m, "re", False)):
		out.update(re_sd=torch.exp(m.log_re_sd).detach().tolist())
	if(getattr(m, "dmode", None) is not None):
		out.update(dmode=m.dmode, d_amplitude=float(2 * torch.tanh(m.raw_gd)) if m.dmode!="sep" else None, d_modes=m.d.detach().tolist() if m.dmode=="sep" else None)
	if(getattr(m, "law", "linear")=="paola"):
		out.update(law="paola", tau_hat=float(F.softplus(m.raw_tauhat)), gamma=float(torch.sigmoid(m.raw_gamma)), c_cr=float(torch.sigmoid(m.raw_ccr)))
	out.update(s=m.s.detach().tolist(), b=float(m.head.bias), b_t=float(m.b_t), g_c=float(m.g_c), g_u=float(m.g_u), x_scale=m.x_scale.tolist(),
		s_nonzero=int((m.s.abs()>1e-3).sum()), r=m.r.detach().tolist() if m.slope else None, A_norm=float(m.A.weight.norm()) if m.A is not None else 0.,
		Ar_norm=float(m.Ar.weight.norm()) if getattr(m, "Ar", None) is not None else 0.)
	return out

@torch.no_grad()
def contributions(m, Pn, idx, E, times=(0., 2., 4.)):
	"""Spread over participants of each hazard term at the given times, and of the rate maps."""
	c0=torch.tensor(np.stack([Pn[i]["tau0"] for i in idx]), dtype=torch.float32)
	a0=torch.tensor(np.stack([Pn[i]["amy0"] for i in idx]), dtype=torch.float32)
	z=torch.tensor(E[idx], dtype=torch.float32)
	g=np.asarray(times, float)
	Y=m.solve(c0, a0, z, torch.zeros(len(idx), 0), torch.tensor(g, dtype=torch.float32), method="rk4", options={"step_size": CFG["step"]})
	R=m.R
	out={}
	for t in times:
		k=int(np.argmin(np.abs(g - t)))
		for j, nm in enumerate(["tau", "amyloid", "atrophy"]):
			x=Y[k, :, j * R:(j + 1) * R] / m.x_scale[j]
			out[f"sd_{nm}_t{t:g}"]=float((x @ (m.Q @ m.s[j])).std())
	mm=m.rate_maps(z)
	if(m.slope):
		for k in [0, len(times) - 1]:
			dc, _, du=m.derivs(Y[k, :, :R], Y[k, :, R:2 * R], Y[k, :, 2 * R:3 * R])
			out[f"sd_slope_t{times[k]:g}"]=float(m.hazard_slope(dc, du).std())
	if(m.rhead):
		dr=m.slope_maps(z) @ m.Q.T
		out.update(rhead_tau_sd=float(dr[:, 0].std(0).mean()), rhead_atrophy_sd=float(dr[:, 1].std(0).mean()),
			r_pop_tau_absmean=float((m.Q @ m.r[0]).abs().mean()), r_pop_atrophy_absmean=float((m.Q @ m.r[1]).abs().mean()))
	out.update(rate_tau_sd=float(mm[:, 0].std()), rate_atrophy_sd=float(mm[:, 1].std()),
		clamp_share_participants=float((mm.abs()>=M_CLAMP - 1e-6).flatten(1).any(1).float().mean()),
		clamp_share_entries=float((mm.abs()>=M_CLAMP - 1e-6).float().mean()))
	return out

@torch.no_grad()
def coverage(m, Pn, idx, E, traj_sd, level=0.8, K=64):
	"""Share of observed regional values after the landmark inside the central `level` predictive interval (model draws + Gaussian
	observation noise with the learned SDs; deterministic models: observation noise only), per modality (tau, vol)."""
	c0=torch.tensor(np.stack([Pn[i]["tau0"] for i in idx]), dtype=torch.float32)
	a0=torch.tensor(np.stack([Pn[i]["amy0"] for i in idx]), dtype=torch.float32)
	z=torch.tensor(E[idx], dtype=torch.float32)
	R=m.R
	ts=sorted({round(float(t), 2) for i in idx for t in Pn[i]["t_tau"]})
	g=torch.tensor([0.] + ts, dtype=torch.float32)
	gen=torch.Generator().manual_seed(1)
	eps=(torch.randn(K, len(idx), 2, generator=gen) * torch.exp(m.log_re_sd)) if m.re else torch.zeros(K, len(idx), 2)
	Y=m.solve_samples(c0, a0, z, g, eps, options={"step_size": CFG["step"]})
	out={}
	for mod, sl, kv, sdk in [("tau", slice(0, R), "tau", 0), ("vol", slice(2 * R, 3 * R), "vol", 2)]:
		hit, tot=0, 0
		for j, i in enumerate(idx):
			for t, v in zip(Pn[i]["t_tau"], Pn[i][kv]):
				k=int(np.argmin(np.abs(g.numpy() - t)))
				v=np.asarray(v, float)
				ok=np.isfinite(v)
				draws=Y[k, :, j, sl].numpy()
				draws=(np.maximum(draws, 0.) if mod=="tau" else draws) + np.random.default_rng(j).normal(0, traj_sd[sdk], draws.shape)
				lo, hi=np.quantile(draws, (1 - level) / 2, 0), np.quantile(draws, 1 - (1 - level) / 2, 0)
				hit+=int(((v>=lo) & (v<=hi))[ok].sum())
				tot+=int(ok.sum())
		out[f"coverage_{mod}"]=hit / tot if tot else float("nan")
	return out
