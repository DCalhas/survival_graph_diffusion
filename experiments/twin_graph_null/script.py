import sys

sys.path.append("../../")

import os

import glob

import json

import numpy as np

import pandas as pd

import torch

import warnings
warnings.filterwarnings("ignore")

import autocurve.survival.ode as ode

from autocurve.survival.eval import antolini_c, ibs_train_ipcw

import argparse

parser=argparse.ArgumentParser(prog='TwinGraphNull', description='This script tests the brain graph of the rate-map ODE against degree-preserving null graphs refitted with the same code: per graph the held-out forecast MAE, CDR 0.5 C-index and IBS and the held-out NLL terms of the training objective, then the one-sided rank p = (1 + #{null <= real}) / (N + 1), effect sizes and the no-diffusion refit', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='folder with regional_adni.pt and regional_nacc.pt', action='store')
parser.add_argument('-r', '--real_cv', type=str, required=True, help='twin_cv output of the real graph (rm_pet)', action='store')
parser.add_argument('-d', '--nodiff_cv', type=str, required=True, help='twin_cv output of rm_pet_nodiff', action='store')
parser.add_argument('-N', '--null_cv', type=str, required=True, help='folder with one twin_cv output per null graph (rw0, rw1, ...)', action='store')
parser.add_argument('-rn', '--real_nacc', type=str, required=True, action='store')
parser.add_argument('-dn', '--nodiff_nacc', type=str, required=True, action='store')
parser.add_argument('-Nn', '--null_nacc', type=str, required=True, action='store')
parser.add_argument('-p', '--pinned', type=int, default=20, help='number of pre-specified null graphs (rw0..rw<p-1>)', action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))

DA=torch.load(os.path.join(options.cohort, "regional_adni.pt"), weights_only=False)
PA=DA["patients"]
PN=torch.load(os.path.join(options.cohort, "regional_nacc.pt"), weights_only=False)["patients"]
dA, eA=ode.durations(PA)
stA=np.array([p["stage"] for p in PA])
dN, eN=ode.durations(PN)
stN=np.array([p["stage"] for p in PN])
NULLS=sorted({os.path.basename(x) for x in glob.glob(os.path.join(options.null_cv, "rw*"))}, key=lambda g: int(g[2:]))
GRAPHS=["real"] + NULLS + ["nodiff"]
LOWER={"mae_tau": True, "mae_vol": True, "mae_amy": True, "ibs05": True, "c05": False, "nll_joint": True, "nll_surv": True, "nll_traj_tau": True, "nll_traj_amy": True, "nll_traj_vol": True}

@torch.no_grad()
def nll_terms(m, Pn, idx, traj_sd):
	"""Per-participant held-out NLL terms of the training objective: survival, tau, amyloid, volume."""
	b=ode.batch(Pn, idx, [], np.zeros((len(Pn), 0), np.float32)[idx], np.zeros((len(idx), 0)))
	Y=m.solve(b["c0"], b["a0"], b["z"], b["x"], b["t_grid"], method="rk4", options={"step_size": ode.CFG["step"]})
	log_sd=torch.log(torch.tensor(traj_sd, dtype=torch.float32))
	R, ar=m.R, torch.arange(Y.shape[1])
	Lam=Y[..., 3 * R + 1]
	LamL, LamR=Lam[b["iL"], ar], Lam[b["iR"], ar]
	out={"nll_surv": -torch.where(b["event"], -LamL + ode.log1mexp((LamR - LamL).clamp_min(1e-8)), -LamL)}
	for k, (nm, sl) in enumerate([("tau", slice(0, R)), ("amy", slice(R, 2 * R)), ("vol", slice(2 * R, 3 * R))]):
		pred=Y[b["i_obs"][k], ar[:, None], sl]
		pred=pred.clamp_min(0.) if k<2 else pred
		mk=b["mask"][k]
		nll=0.5 * (((pred - b["obs"][k]) / log_sd[k].exp()) ** 2 + 2 * log_sd[k]) * mk
		n=mk.flatten(1).sum(1)
		out[f"nll_traj_{nm}"]=ode.CFG["w_traj"][k] * torch.where(n>0, nll.flatten(1).sum(1) / n.clamp_min(1.), torch.zeros_like(n))
	out["nll_joint"]=out["nll_surv"] + out["nll_traj_tau"] + out["nll_traj_amy"] + out["nll_traj_vol"]
	assert torch.allclose(-ode.patient_loglik(m, Y, b, log_sd), out["nll_joint"], atol=1e-4), "decomposition does not reproduce patient_loglik"
	return {k: float(v.mean()) for k, v in out.items()}

def adni_graph(g, folds=range(5)):
	dirn={"real": options.real_cv, "nodiff": options.nodiff_cv}.get(g, os.path.join(options.null_cv, g))
	arm="rm_pet_nodiff" if g=="nodiff" else "rm_pet"
	ms=[]
	for k in folds:
		base=os.path.join(dirn, f"s1_f{k}", arm)
		if(not all(os.path.exists(base + s) for s in ["_curves.npz", "_forecast.npz", "_model.pt", "_params.json"])):
			return None
		tr, te=ode.folds(PA, 1)[k]
		m05=stA[te]==0.5
		Z=np.load(base + "_curves.npz")
		F=np.load(base + "_forecast.npz", allow_pickle=True)
		err=np.nanmean(np.abs(F["model"] - F["obs"]), 1)
		r={f"mae_{mod}": float(pd.Series(err[F["mod"]==mod]).groupby(F["rid"][F["mod"]==mod]).mean().mean()) for mod in ["tau", "vol", "amy"]}
		ok=np.isfinite(Z["S"]).all()
		r.update(c05=antolini_c(Z["grid"], Z["S"][:, m05], dA[te][m05], eA[te][m05]) if ok else np.nan,
			ibs05=ibs_train_ipcw(Z["grid"], Z["S"][:, m05], dA[te][m05], eA[te][m05], dA[tr], eA[tr]) if ok else np.nan)
		m, ck=ode.load_model(base + "_model.pt", DA["W"], DA["nodes"])
		Pn=ode.transform(PA, *ck["ref"])
		sd=json.load(open(base + "_params.json"))["traj_sd"]
		r.update(nll_terms(m, Pn, list(te), sd))
		ms.append(r)
	return {q: float(np.mean([r[q] for r in ms])) for q in ms[0]}

def nacc_graph(g):
	dirn={"real": options.real_nacc, "nodiff": options.nodiff_nacc}.get(g, os.path.join(options.null_nacc, g))
	arm="rm_pet_nodiff" if g=="nodiff" else "rm_pet"
	base=os.path.join(dirn, f"{arm}_s1")
	if(not all(os.path.exists(base + s) for s in ["_curves.npz", "_forecast.csv", "_model.pt", "_info.json"])):
		return None
	Z=np.load(base + "_curves.npz")
	F=pd.read_csv(base + "_forecast.csv")
	m05=stN==0.5
	ok=np.isfinite(Z["S"]).all()
	r={f"mae_{mod}": float(h.groupby("id").model.mean().mean()) for mod, h in F.groupby("mod")}
	r.update(c05=antolini_c(Z["grid"], Z["S"][:, m05], dN[m05], eN[m05]) if ok else np.nan, ibs05=ibs_train_ipcw(Z["grid"], Z["S"][:, m05], dN[m05], eN[m05], dN[m05], eN[m05]) if ok else np.nan)
	m, ck=ode.load_model(base + "_model.pt", DA["W"], DA["nodes"])
	sd=json.load(open(base + "_info.json"))["traj_sd"]
	Pn=[dict(p, vol=np.full((len(p["t_tau"]), m.R), np.nan)) for p in ode.transform(PN, *ck["ref"])]#volume terms excluded: NACC volumes are relative to the landmark MRI
	t=nll_terms(m, Pn, list(range(len(PN))), sd)
	t.pop("nll_traj_vol")
	r.update(t)
	return r

def stats(G, metric, first=None):
	"""first=N: only the pinned nulls rw0..N-1; None: every null graph."""
	nulls=[g for g in G if g.startswith("rw") and (first is None or int(g[2:])<first) and G[g] is not None and np.isfinite(G[g].get(metric, np.nan))]
	if(G.get("real") is None or not nulls or metric not in G["real"]):
		return None
	x=np.array([G[g][metric] for g in nulls])
	real=G["real"][metric]
	low=LOWER[metric]
	better_or_eq=np.sum(x<=real) if low else np.sum(x>=real)
	med=float(np.median(x))
	out=dict(real=real, n_null=len(x), null_mean=float(x.mean()), null_sd=float(x.std(ddof=1)) if len(x)>1 else None, null_median=med, null_min=float(x.min()), null_max=float(x.max()),
		delta=real - med, delta_pct=100 * (real - med) / abs(med) if med else None, z=float((real - x.mean()) / x.std(ddof=1)) if len(x)>1 and x.std(ddof=1)>0 else None,
		rank_p=float((1 + better_or_eq) / (len(x) + 1)), direction="lower is better" if low else "higher is better")
	if(G.get("nodiff") is not None and metric in G["nodiff"]):
		out.update(nodiff=G["nodiff"][metric], nodiff_minus_real=G["nodiff"][metric] - real)
	return out

res={}
for cohort, fn in [("adni", adni_graph), ("nacc", nacc_graph)]:
	G={g: fn(g) for g in GRAPHS}
	missing=[g for g, v in G.items() if v is None]
	G={g: v for g, v in G.items() if v is not None}
	res[cohort]=dict(missing=missing, stats_pinned={q: stats(G, q, options.pinned) for q in LOWER}, stats_all_nulls={q: stats(G, q) for q in LOWER}, per_graph=G)
	print(cohort, "graphs", len(G), "missing", missing, flush=True)
	for q, v in res[cohort]["stats_pinned"].items():
		if(v):
			print("  %-14s real %.5f null median %.5f delta %% %s rank p %.3f nodiff - real %s" % (q, v["real"], v["null_median"], "-" if v["delta_pct"] is None else "%.3f" % v["delta_pct"], v["rank_p"],
				"-" if v.get("nodiff_minus_real") is None else "%.5f" % v["nodiff_minus_real"]))
json.dump(res, open(os.path.join(options.save_path, "graph_null.json"), "w"), indent=1, default=float)
