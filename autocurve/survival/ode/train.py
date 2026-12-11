"""Training of the rate-map ODE and of the Cox baselines on the same folds (full-batch Adam, fixed-step RK4)."""
import numpy as np

import pandas as pd

import torch

from lifelines import CoxPHFitter

from sklearn.model_selection import StratifiedKFold

from autocurve.survival.ode.models import RateMapODE, RE_K_TRAIN, LOGW_LO, LOGW_HI, RIDGE_FULLW, GRAD_CLIP, log1mexp, gaussian_nll_per_patient

CFG=dict(n_folds=5, epochs=400, lr=1e-2, l1=1e-1, step=0.05, w_traj=[1., 1., 1.], cox_pen=0.01,
	ridge_grid=[0.1, 1., 10., 100.], n_grid=200, grid_q=90, round_t=0.05)#times rounded to the solver step

DEV="cuda" if torch.cuda.is_available() else "cpu"

def durations(P):
	return np.array([p["R"] if p["event"] else p["L"] for p in P]), np.array([p["event"] for p in P], int)

def folds(P, seed, n_folds=5):
	"""Stratified (event x landmark stage) folds, as (train, test) index arrays."""
	d, e=durations(P)
	strat=e * 2 + np.array([p["stage"]==0.5 for p in P], int)
	return list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(d, strat))

def time_grid(P):
	d, _=durations(P)
	return np.linspace(0, np.percentile(d, CFG["grid_q"]), CFG["n_grid"])

def standardise(tr, te):
	mu, sd=tr.mean(0), tr.std(0) + 1e-8
	return (tr - mu) / sd, (te - mu) / sd

def cox_curves(Xtr, dtr, etr, Xte, grid, pen):
	cols=["x%d" % i for i in range(Xtr.shape[1])]
	df=pd.DataFrame(Xtr, columns=cols).assign(T=np.maximum(dtr, 1e-3), E=etr)
	m=CoxPHFitter(penalizer=pen).fit(df, "T", "E")
	return m.predict_survival_function(pd.DataFrame(Xte, columns=cols), times=grid).values, m

def inner_ridge(Xtr, dtr, etr, seed):
	"""Ridge Cox penalty by inner 5-fold CV of the partial log-likelihood."""
	sc={}
	for pen in CFG["ridge_grid"]:
		s=[]
		for itr, iva in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr, etr):
			cols=["x%d" % i for i in range(Xtr.shape[1])]
			m=CoxPHFitter(penalizer=pen).fit(pd.DataFrame(Xtr[itr], columns=cols).assign(T=np.maximum(dtr[itr], 1e-3), E=etr[itr]), "T", "E")
			s.append(m.score(pd.DataFrame(Xtr[iva], columns=cols).assign(T=np.maximum(dtr[iva], 1e-3), E=etr[iva])))
		sc[pen]=float(np.mean(s))
	return max(sc, key=sc.get), sc

def batch(P, idx, extra_t, Z, C):
	"""Time grid (rounded union of outcome and visit times) and indices for the ODE loss."""
	r=lambda t: np.round(np.asarray(t, float) / CFG["round_t"]) * CFG["round_t"]
	ts=[0.] + list(r(extra_t))
	for i in idx:
		p=P[i]
		ts+=[r(p["L"])] + ([r(p["R"])] if p["event"] else []) + list(r(p["t_tau"])) + list(r(p["t_amy"]))
	grid=np.unique(np.r_[ts])
	pos={round(float(t), 6): k for k, t in enumerate(grid)}
	ix=lambda t: pos[round(float(r(t)), 6)]
	B, R=len(idx), len(P[0]["tau0"])
	iL=[ix(P[i]["L"]) for i in idx]
	iR=[ix(P[i]["R"]) if P[i]["event"] else ix(P[i]["L"]) for i in idx]
	out={"t_grid": torch.tensor(grid, dtype=torch.float32), "iL": torch.tensor(iL), "iR": torch.tensor(iR),
		"event": torch.tensor([P[i]["event"] for i in idx]), "i_obs": [], "obs": [], "mask": []}
	for key_t, key_v in [("t_tau", "tau"), ("t_amy", "amy"), ("t_tau", "vol")]:
		V=max(1, max(len(P[i][key_t]) for i in idx))
		I=torch.zeros(B, V, dtype=torch.long)
		O=torch.zeros(B, V, R)
		M=torch.zeros(B, V, R)
		for b, i in enumerate(idx):
			for v, t in enumerate(P[i][key_t]):
				I[b, v]=ix(t)
				y=torch.tensor(P[i][key_v][v], dtype=torch.float32)
				ok=torch.isfinite(y)
				O[b, v]=torch.where(ok, y, torch.zeros_like(y))
				M[b, v]=ok.float()
		out["i_obs"].append(I)
		out["obs"].append(O)
		out["mask"].append(M)
	out["c0"]=torch.tensor(np.stack([P[i]["tau0"] for i in idx]), dtype=torch.float32)
	out["a0"]=torch.tensor(np.stack([P[i]["amy0"] for i in idx]), dtype=torch.float32)
	out["z"]=torch.tensor(Z, dtype=torch.float32)
	out["x"]=torch.tensor(C, dtype=torch.float32)
	return out

def nonneg_states(P, tr):
	"""States must be >= 0: c = max(SUVR - r, 0), r = training 5th percentile of landmark regional SUVR (per tracer family); follow-up
	observations on the same scale. Returns the transformed participants and (r_c, r_a)."""
	r_c=np.percentile(np.concatenate([P[i]["tau0"] for i in tr]) + 1, 5)
	r_a=np.percentile(np.concatenate([P[i]["amy0"] for i in tr]) + 1, 5)
	return transform(P, r_c, r_a), (float(r_c), float(r_a))

def transform(P, r_c, r_a):
	"""Apply given state references (e.g. the training cohort's) to participants."""
	f=lambda x, r: np.maximum(np.asarray(x, float) + 1 - r, 0.)
	return [dict(p, tau0=f(p["tau0"], r_c), amy0=f(p["amy0"], r_a), tau=f(p["tau"], r_c), amy=f(p["amy"], r_a)) for p in P]

def capacities(Pn, tr):
	return (1.2 * float(np.max([Pn[i]["tau0"] for i in tr])), 1.2 * float(np.max([Pn[i]["amy0"] for i in tr])))

def population_slopes(P, tr):
	"""Training regional annual change, least squares through the origin of (y_t - y_0) on t, pooled over follow-up visits."""
	out={}
	for mod, (kt, kv, k0) in {"tau": ("t_tau", "tau", "tau0"), "amy": ("t_amy", "amy", "amy0"), "vol": ("t_tau", "vol", None)}.items():
		num, den=0., 0.
		for i in tr:
			p=P[i]
			for v, t in enumerate(p[kt]):
				dy=np.asarray(p[kv][v]) - (p[k0] if k0 else 0.)
				num=num + np.nan_to_num(dy) * t
				den=den + np.isfinite(dy) * t * t
		out[mod]=num / np.maximum(den, 1e-12)
	return out

def x_scale(Pn, tr):
	"""Per-modality state scale sigma_m: training SD of landmark tau, landmark amyloid and follow-up log volume ratio."""
	c=np.concatenate([Pn[i]["tau0"] for i in tr])
	a=np.concatenate([Pn[i]["amy0"] for i in tr])
	v=np.concatenate([np.ravel(np.asarray(x, float)) for i in tr for x in Pn[i]["vol"]] or [np.array([1.])])
	sv=float(np.nanstd(v)) if np.isfinite(v).sum()>1 else 1.
	return [float(np.std(c)) + 1e-6, float(np.std(a)) + 1e-6, sv + 1e-6]

def rate_scale(Pn, tr):
	"""Training SD of observed annual change (tau: (tau_v - tau0) / t, atrophy: log volume ratio / t), visits with t > 0.25 y."""
	dc, du=[], []
	for i in tr:
		p=Pn[i]
		for v, t in enumerate(p["t_tau"]):
			if(t>0.25):
				dc.append((np.asarray(p["tau"][v], float) - p["tau0"]) / t)
				du.append(np.asarray(p["vol"][v], float) / t)
	sd=lambda L: float(np.nanstd(np.concatenate(L))) if L and np.isfinite(np.concatenate(L)).sum()>1 else 1.
	return [sd(dc) + 1e-6, sd(du) + 1e-6]

def c_cr_init(Pn, tr, K_c):
	"""Initial Paola threshold: training median of landmark regional c / K_c (outcome-free)."""
	return float(np.clip(np.median(np.concatenate([Pn[i]["tau0"] for i in tr]) / K_c), 0.01, 0.95))

def loss(m, Y, b, log_sd, l2, use_surv):
	"""Interval-censored survival (event in (L, R]: log[S(L) - S(R)]; censored at L: log S(L)) + trajectory NLL + L1 on s."""
	R, ar=m.R, torch.arange(Y.shape[1])
	Lam=Y[..., 3 * R + 1]
	LamL, LamR=Lam[b["iL"], ar], Lam[b["iR"], ar]
	surv=-torch.where(b["event"], -LamL + log1mexp((LamR - LamL).clamp_min(1e-8)), -LamL).mean() if use_surv else torch.zeros(())
	traj=0.
	for k, sl in enumerate([slice(0, R), slice(R, 2 * R), slice(2 * R, 3 * R)]):
		pred=Y[b["i_obs"][k], ar[:, None], sl]
		pred=pred.clamp_min(0.) if k<2 else pred#fixed-step RK4 can dip a hair below 0 near c, a = 0
		traj=traj + CFG["w_traj"][k] * gaussian_nll_per_patient(pred, b["obs"][k], b["mask"][k], log_sd[k])
	reg=(CFG["l1"] * m.s.abs().sum() if use_surv else 0.) + 0.5 * l2 * m.head.weight.pow(2).sum() + 0.5 * l2 * m.clin.weight.pow(2).sum()
	return surv + traj + reg

def patient_loglik(m, Y, b, log_sd):
	"""Per-participant log-likelihood (B,): the survival and trajectory terms of `loss`."""
	R, ar=m.R, torch.arange(Y.shape[1], device=Y.device)
	Lam=Y[..., 3 * R + 1]
	LamL, LamR=Lam[b["iL"], ar], Lam[b["iR"], ar]
	ll=torch.where(b["event"], -LamL + log1mexp((LamR - LamL).clamp_min(1e-8)), -LamL)
	for k, sl in enumerate([slice(0, R), slice(R, 2 * R), slice(2 * R, 3 * R)]):
		pred=Y[b["i_obs"][k], ar[:, None], sl]
		pred=pred.clamp_min(0.) if k<2 else pred
		mk=b["mask"][k]
		nll=0.5 * (((pred - b["obs"][k]) / log_sd[k].exp()) ** 2 + 2 * log_sd[k]) * mk
		n=mk.flatten(1).sum(1)
		ll=ll - CFG["w_traj"][k] * torch.where(n>0, nll.flatten(1).sum(1) / n.clamp_min(1.), torch.zeros_like(n))
	return ll

def _to(b, dev):
	return {k: ([t.to(dev) for t in v] if isinstance(v, list) else v.to(dev)) for k, v in b.items()}

def fit(P, tr, Etr, Lap, K, seed, fb, l2, xs, epochs=None, l1=None, l2_A=None, rs=None, rhead=False, law="linear", c_cr0=0.8, dmode=None, surv=True, re=False,
		nodiff=False, gmode=None):
	"""Fit a RateMapODE on participants tr. Etr: (n_tr, d_e) rate-head inputs (d_e = 0: population rates). l2: ridge on the rate head
	(and graph head); l2_A / l1: ridge / L1 overrides; nodiff: kappa fixed at ~0; surv=False: trajectory loss only (hazard frozen).
	Returns (model, training history, learned trajectory SDs)."""
	torch.manual_seed(seed)
	m=RateMapODE(Lap, K[0], K[1], Etr.shape[1], xs, fb, r_scale=rs, rhead=rhead, law=law, c_cr0=c_cr0, dmode=dmode, re=re, gmode=gmode)
	if(nodiff):
		with torch.no_grad():
			m.raw["kappa"].fill_(-50.)
		m.raw["kappa"].requires_grad_(False)
	if(not surv):
		for q in [m.s, m.head.bias, m.b_t]:
			q.requires_grad_(False)
	with torch.no_grad():#start at a constant hazard = training event rate
		d, e=durations([P[i] for i in tr])
		m.head.bias.fill_(float(np.log(e.sum() / d.sum())))
	m=m.to(DEV)
	log_sd=torch.nn.Parameter(torch.log(torch.full((3,), 0.1, device=DEV)))
	b=_to(batch(P, tr, [], Etr, np.zeros((len(tr), 0))), DEV)
	opt=torch.optim.Adam([q for q in m.parameters() if q.requires_grad] + [log_sd], lr=CFG["lr"])
	hist=[]
	x0=torch.stack([b["c0"], b["a0"], torch.zeros_like(b["c0"])], 1)
	for ep in range(epochs or CFG["epochs"]):
		opt.zero_grad()
		with torch.no_grad():
			m.eta_bar.fill_(float((m.head.bias + m.hazard_state(x0)).mean()))
		if(m.re):#Monte Carlo marginal likelihood over participant log-rates
			eps=torch.randn(RE_K_TRAIN, len(tr), 2, device=b["c0"].device) * torch.exp(m.log_re_sd)
			Ys=m.solve_samples(b["c0"], b["a0"], b["z"], b["t_grid"], eps, options={"step_size": CFG["step"]})
			llk=torch.stack([patient_loglik(m, Ys[:, kk], b, log_sd) for kk in range(RE_K_TRAIN)])
			L=-(torch.logsumexp(llk, 0) - np.log(RE_K_TRAIN)).mean() + CFG["l1"] * m.s.abs().sum()
			Y=Ys[:, 0]
		else:
			Y=m.solve(b["c0"], b["a0"], b["z"], b["x"], b["t_grid"], method="rk4", options={"step_size": CFG["step"]})
			L=loss(m, Y, b, log_sd, l2, surv)
		if(l1 is not None):
			L=L + (l1 - CFG["l1"]) * m.s.abs().sum()
		if(m.slope):
			L=L + (CFG["l1"] if l1 is None else l1) * m.r.abs().sum()
		if(m.A is not None):
			L=L + 0.5 * (l2 if l2_A is None else l2_A) * m.A.weight.pow(2).sum()
		if(m.Ar is not None):
			L=L + 0.5 * l2 * m.Ar.weight.pow(2).sum()
		if(getattr(m, "G", None) is not None):
			if(m.gmode=="fullw"):#weak ridge, population prior in weight space
				L=L + 0.5 * RIDGE_FULLW * m.G.weight.pow(2).sum() + 0.5 * RIDGE_FULLW * (torch.exp(m.G.bias.clamp(LOGW_LO, LOGW_HI)) - torch.exp(m.omega0)).pow(2).sum()
			else:
				L=L + 0.5 * (l2 if l2_A is None else l2_A) * m.G.weight.pow(2).sum()
				L=L + 0.5 * (l2 if l2_A is None else l2_A) * (m.G.bias - (m.omega0 if m.gmode=="full" else 0.)).pow(2).sum()
		if(getattr(m, "dmode", None)=="sep"):
			L=L + 0.5 * l2 * m.d.pow(2).sum()
		L.backward()
		if(getattr(m, "G", None) is not None and torch.isfinite(L)):
			torch.nn.utils.clip_grad_norm_([q for q in m.parameters() if q.requires_grad] + [log_sd], GRAD_CLIP)
		opt.step()
		if(ep % 50==0 or ep==(epochs or CFG["epochs"]) - 1):
			eta=m.eta_path(Y, b["t_grid"])
			hist.append(dict(ep=ep, loss=L.item(), g_c=float(m.g_c), g_u=float(m.g_u), max_abs_eta=float(eta.abs().max()), max_eta=float(eta.max()),
				s_l1=float(m.s.abs().sum()), A_norm=float(m.A.weight.norm()) if m.A is not None else 0.,
				Ar_norm=float(m.Ar.weight.norm()) if m.Ar is not None else 0., re_sd=torch.exp(m.log_re_sd).tolist() if m.re else None))
	with torch.no_grad():#training trajectory NLL per modality (diagnostic)
		Y=m.solve(b["c0"], b["a0"], b["z"], b["x"], b["t_grid"], method="rk4", options={"step_size": CFG["step"]})
		ar=torch.arange(Y.shape[1])
		R=m.R
		hist[-1]["train_traj_nll"]=[float(gaussian_nll_per_patient((lambda q: q.clamp_min(0.) if k<2 else q)(Y[b["i_obs"][k], ar[:, None], sl]),
			b["obs"][k], b["mask"][k], log_sd[k])) for k, sl in enumerate([slice(0, R), slice(R, 2 * R), slice(2 * R, 3 * R)])]
	m=m.cpu()
	m._m=None
	m._dr=None
	m._gQ=m._gL=m._glam=None
	return m, hist, torch.exp(log_sd.detach().cpu()).tolist()

def arm_options(arm):
	"""Model options encoded in an arm name (suffixes): _fb, _l1lo, _ridgelo, _slope, _rhead, _dfb / _dfbL / _dtied / _dsep, _traj, _re,
	_nodiff, _geig / _gfull / _gfullw."""
	dmode={"_dfbL": "dfbL", "_dfb": "dfb", "_dtied": "tied", "_dsep": "sep"}.get(next((k for k in ["_dfbL", "_dfb", "_dtied", "_dsep"] if arm.endswith(k)), ""), None)
	gmode="eig" if arm.endswith("_geig") else "full" if arm.endswith("_gfull") else "fullw" if arm.endswith("_gfullw") else None
	return dict(fb=arm.endswith("_fb"), l1=0.01 if arm.endswith("_l1lo") else None, l2_A=1e-3 if arm.endswith("_ridgelo") else None,
		slope=arm.endswith(("_slope", "_rhead")), rhead=arm.endswith("_rhead"), dmode=dmode, surv=not arm.endswith("_traj"), re=arm.endswith("_re"),
		nodiff=arm.endswith("_nodiff"), gmode=gmode)

def encoder_of(arm):
	"""Rate-head input of an arm: None (population rates), "brainiac", "medsiglip", "feat", "feat_nocdr" or "plasma"."""
	enc=next((e for e in ["brainiac", "medsiglip", "feat", "plasma"] if e in arm), None)
	return ("feat_nocdr" if "nocdr" in arm else "feat") if enc=="feat" else enc
