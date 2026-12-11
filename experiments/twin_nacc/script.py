import sys

sys.path.append("../../")

import os

import json

import time

import numpy as np

import pandas as pd

import torch

import warnings
warnings.filterwarnings("ignore")

import autocurve.survival.ode as ode

from autocurve.survival.eval import ibs_train_ipcw, antolini_c, interval_nll

from autocurve.mri.datasets import adni_landmark_tau_images, nacc_landmark_tau_images

import argparse

parser=argparse.ArgumentParser(prog='TwinNACC', description='This script fits one arm of the rate-map ODE (or a Cox baseline) on all ADNI participants and evaluates it on the NACC cohort: survival curves, C-index, IBS with the NACC censoring distribution, interval-censored NLL and forecast errors at NACC follow-ups', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='folder with regional_adni.pt, regional_nacc.pt and the feature tables (experiments/twin_cohort)', action='store')
parser.add_argument('-a', '--arm', type=str, required=True, action='store')
parser.add_argument('-s', '--seed', type=int, default=1, action='store')
parser.add_argument('-l', '--law', type=str, default="paola", choices=["linear", "paola"], action='store')
parser.add_argument('-G', '--graph', type=str, default="homotopic", action='store')
parser.add_argument('-sc', '--sc_graph', type=str, default=None, action='store')
parser.add_argument('-E', '--embeddings', type=str, default=None, help='directory with emb_<adni|nacc>_<encoder>.npz, pet_index.csv and nacc_pet_index.csv (image arms)', action='store')
parser.add_argument('-U', '--ucb_tau', type=str, default=None, help='UCBERKELEY_TAU_6MM.csv.gz (image arms)', action='store')
parser.add_argument('-e', '--epochs', type=int, default=None, help='smoke tests only', action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

arm=options.arm
seed=options.seed
law=options.law
graph=options.graph
save_path=options.save_path
os.makedirs(save_path, exist_ok=True)

torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))

A=torch.load(os.path.join(options.cohort, "regional_adni.pt"), weights_only=False)
PA=A["patients"]
PN=torch.load(os.path.join(options.cohort, "regional_nacc.pt"), weights_only=False)["patients"]
tr=np.arange(len(PA))
dA, eA=ode.durations(PA)
dN, eN=ode.durations(PN)
grid=ode.time_grid(PN)
XrA=np.stack([np.r_[p["tau0"], p["amy0"]] for p in PA])
XrN=np.stack([np.r_[p["tau0"], p["amy0"]] for p in PN])
XsA=np.c_[[p["meta_temporal"] for p in PA], [p["centiloid"] for p in PA]]
XsN=np.c_[[p["meta_temporal"] for p in PN], [p["centiloid"] for p in PN]]
Lap=ode.laplacian(ode.graph_W(A["W"], [str(n) for n in A["nodes"]], graph, options.sc_graph))

t0=time.time()
enc=ode.encoder_of(arm)
info={"arm": arm, "seed": seed}
XtrR, _=ode.standardise(XrA, XrN)
pen, info["ridge_cv"]=ode.inner_ridge(XtrR, dA, eA, 1)
info["ridge_pen"]=pen
if(enc=="plasma"):#plasma is ADNI only: NACC gets the population bias
	EA, okA=ode.plasma_matrix(os.path.join(options.cohort, "plasma_landmark_adni.csv"), PA, tr)
	EN=np.zeros((len(PN), EA.shape[1]), np.float32)
	okN=np.zeros(len(PN), bool)
	info.update(n_img_adni=int(okA.sum()), n_img_nacc=0)
elif(enc in ("feat", "feat_nocdr")):
	nc=enc=="feat_nocdr"
	E=ode.feature_matrix(np.r_[ode.features(os.path.join(options.cohort, "feat_landmark_adni.csv"), PA, "RID", nc), ode.features(os.path.join(options.cohort, "feat_landmark_nacc.csv"), PN, "NACCID", nc)], tr, nc)
	EA, EN=E[:len(PA)], E[len(PA):]
	okN=np.ones(len(PN), bool)
	info.update(n_img_adni=len(PA), n_img_nacc=len(PN))
	lo, hi=np.percentile(EA, 1, 0), np.percentile(EA, 99, 0)
	info["domain_shift"]=dict(pct_nacc_outside_adni_1_99=float(100 * ((EN<lo) | (EN>hi)).mean()), pct_adni_outside_1_99=float(100 * ((EA<lo) | (EA>hi)).mean()))
elif(enc):
	mask=lambda ds: os.path.join(options.embeddings, f"emb_{ds}_brainiac.npz") if enc!="brainiac" else None
	XA, okA=ode.embeddings(os.path.join(options.embeddings, f"emb_adni_{enc}.npz"), PA, adni_landmark_tau_images({p["RID"] for p in PA}, options.ucb_tau, os.path.join(options.embeddings, "pet_index.csv")), "RID", mask("adni"))
	XN, okN=ode.embeddings(os.path.join(options.embeddings, f"emb_nacc_{enc}.npz"), PN, nacc_landmark_tau_images({p["NACCID"] for p in PN}, os.path.join(options.embeddings, "nacc_pet_index.csv")), "NACCID", mask("nacc"))
	E=ode.embed_pcs(np.r_[XA, XN], np.r_[okA, okN], tr)
	EA, EN=E[:len(PA)], E[len(PA):]
	info.update(n_img_adni=int(okA.sum()), n_img_nacc=int(okN.sum()))
	lo, hi=np.percentile(EA[okA], 1, 0), np.percentile(EA[okA], 99, 0)
	info["domain_shift"]=dict(median_abs_pc_adni=np.median(np.abs(EA[okA]), 0).round(3).tolist(), median_abs_pc_nacc=np.median(np.abs(EN[okN]), 0).round(3).tolist(),
		pct_nacc_outside_adni_1_99=float(100 * ((EN[okN]<lo) | (EN[okN]>hi)).mean()), pct_adni_outside_1_99=float(100 * ((EA[okA]<lo) | (EA[okA]>hi)).mean()))
else:
	EA, EN=np.zeros((len(PA), 0), np.float32), np.zeros((len(PN), 0), np.float32)
	okN=np.zeros(len(PN), bool)

nll, rows=np.nan, []
if(arm.startswith("cox")):
	X={"cox_scalar": (XsA, XsN), "cox_regional": (XrA, XrN)}.get(arm, (np.c_[XrA, EA], np.c_[XrN, EN]))
	Xtr, Xte=ode.standardise(*X)
	p_=ode.CFG["cox_pen"] if arm=="cox_scalar" else pen
	if(enc):
		p_, info["ridge_cv_enc"]=ode.inner_ridge(Xtr, dA, eA, 1)
		info["ridge_pen"]=p_
	S, _=ode.cox_curves(Xtr, dA, eA, Xte, grid, p_)
else:
	PnA, (r_c, r_a)=ode.nonneg_states(PA, tr)
	PnN=ode.transform(PN, r_c, r_a)
	K=ode.capacities(PnA, tr)
	xs=ode.x_scale(PnA, tr)
	o=ode.arm_options(arm)
	m, hist, sd=ode.fit(PnA, list(tr), EA, Lap, K, seed, o["fb"], pen, xs, options.epochs, l2_A=o["l2_A"], rs=ode.rate_scale(PnA, list(tr)) if o["slope"] else None,
		rhead=o["rhead"], dmode=o["dmode"], surv=o["surv"], re=o["re"], nodiff=o["nodiff"], gmode=o["gmode"], law=law, c_cr0=ode.c_cr_init(PnA, list(tr), K[0]))
	with torch.no_grad():#final-fit check on the training data: max of the full log-hazard
		bt=ode.batch(PnA, list(tr), [], EA, np.zeros((len(PA), 0)))
		Yt=m.solve(bt["c0"], bt["a0"], bt["z"], bt["x"], bt["t_grid"], method="rk4", options={"step_size": ode.CFG["step"]})
		info["final_max_eta"]=float(m.eta_path(Yt, bt["t_grid"]).max())
		info["final_loss_finite"]=bool(torch.isfinite(Yt).all())
	info.update(hist=hist, params=ode.params(m), traj_sd=sd, contributions_nacc=ode.contributions(m, PnN, list(range(len(PN))), EN))
	S, rows=ode.predict_external(m, PnN, EN, np.zeros((len(PN), 0)), grid, ode.population_slopes(PnA, tr))
	nll=interval_nll(grid, S, np.array([p["L"] for p in PN]), np.array([p["R"] for p in PN]), np.array([p["event"] for p in PN])) if np.isfinite(S).all() else np.nan
	ode.save_model(os.path.join(save_path, f"{arm}_s{seed}_model.pt"), m, K, (r_c, r_a), pen, xs, EA.shape[1], law, graph, o, eta_bar=False)

finite=bool(np.isfinite(S).all())
hist=info.get("hist", [])
diverged=(not finite) or any(not np.isfinite(h["loss"]) or h.get("max_eta", -np.inf)>=8 for h in hist) or info.get("final_max_eta", -np.inf)>=8 or not info.get("final_loss_finite", True) or (bool(rows) and not np.isfinite([r["model"] for r in rows]).all())
res=dict(arm=arm, seed=seed, finite=finite, diverged=bool(diverged), ibs=ibs_train_ipcw(grid, S, dN, eN, dN, eN) if finite else np.nan, c=antolini_c(grid, S, dN, eN) if finite else np.nan, nll=nll, sec=round(time.time() - t0, 1))
pd.DataFrame([res]).to_csv(os.path.join(save_path, f"{arm}_s{seed}_metrics.csv"), index=False)
np.savez_compressed(os.path.join(save_path, f"{arm}_s{seed}_curves.npz"), grid=grid, S=S, stage=np.array([p["stage"] for p in PN]), ids=np.array([p["NACCID"] for p in PN]), has_img=okN)
pd.DataFrame(rows).to_csv(os.path.join(save_path, f"{arm}_s{seed}_forecast.csv"), index=False)
json.dump(info, open(os.path.join(save_path, f"{arm}_s{seed}_info.json"), "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print(res, flush=True)
