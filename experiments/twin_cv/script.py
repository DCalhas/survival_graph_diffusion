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

from autocurve.survival.eval import ibs_train_ipcw, antolini_c

from autocurve.mri.datasets import adni_landmark_tau_images

import argparse

parser=argparse.ArgumentParser(prog='TwinCV', description='This script fits the rate-map ODE (regional tau, amyloid and atrophy dynamics coupled to a current-value hazard of dementia) and the Cox baselines on one fold of the ADNI stratified 5-fold cross-validation repeated over 5 seeds, and saves test survival curves, regional forecasts, models and parameters per arm', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='regional_adni.pt from experiments/twin_cohort', action='store')
parser.add_argument('-s', '--seed', type=int, default=1, action='store')
parser.add_argument('-f', '--fold', type=int, default=0, action='store')
parser.add_argument('-a', '--arms', type=str, default="cox_scalar,cox_regional,rm_pet", help='comma separated: cox_scalar, cox_regional, cox_regional_<enc>, rm_pet, rm_<enc> with enc in brainiac, medsiglip, feat, feat_nocdr, plasma, and model suffixes (see autocurve.survival.ode.arm_options)', action='store')
parser.add_argument('-l', '--law', type=str, default="paola", choices=["linear", "paola"], action='store')
parser.add_argument('-G', '--graph', type=str, default="homotopic", help='surface, homotopic, homotopic_rw<N>, sc, sc_rw<N>', action='store')
parser.add_argument('-sc', '--sc_graph', type=str, default=None, help='structural connectome npz (graph sc*)', action='store')
parser.add_argument('-F', '--features', type=str, default=None, help='feat_landmark_adni.csv (feat arms)', action='store')
parser.add_argument('-P', '--plasma', type=str, default=None, help='plasma_landmark_adni.csv (plasma arms)', action='store')
parser.add_argument('-E', '--embeddings', type=str, default=None, help='directory with emb_adni_<encoder>.npz (image arms)', action='store')
parser.add_argument('-I', '--image_index', type=str, default=None, help='pet_index.csv of the ADNI PET download (image arms)', action='store')
parser.add_argument('-U', '--ucb_tau', type=str, default=None, help='UCBERKELEY_TAU_6MM.csv.gz (image arms)', action='store')
parser.add_argument('-e', '--epochs', type=int, default=None, help='smoke tests only', action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

seed=options.seed
fold=options.fold
law=options.law
graph=options.graph
save_path=os.path.join(options.save_path, f"s{seed}_f{fold}")
os.makedirs(save_path, exist_ok=True)

torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))

D=torch.load(options.cohort, weights_only=False)
P=D["patients"]
d, e=ode.durations(P)
grid=ode.time_grid(P)
tr, te=ode.folds(P, seed)[fold]
Xs=np.c_[[p["meta_temporal"] for p in P], [p["centiloid"] for p in P]]
Xr=np.stack([np.r_[p["tau0"], p["amy0"]] for p in P])
Lap=ode.laplacian(ode.graph_W(D["W"], [str(n) for n in D["nodes"]], graph, options.sc_graph))

Xtr2, _=ode.standardise(Xr[tr], Xr[te])
pen, pen_cv=ode.inner_ridge(Xtr2, d[tr], e[tr], seed)
Pn, ref=ode.nonneg_states(P, tr)
K=ode.capacities(Pn, tr)
xs=ode.x_scale(Pn, tr)
slopes=ode.population_slopes(Pn, tr)

emb={}
def inputs(enc):
	"""Rate-head input (n, d_e) and the mask of participants that have it."""
	if(enc not in emb):
		if(enc in ("feat", "feat_nocdr")):
			nc=enc=="feat_nocdr"
			emb[enc]=(ode.feature_matrix(ode.features(options.features, P, "RID", nc), tr, nc), np.ones(len(P), bool))
		elif(enc=="plasma"):
			emb[enc]=ode.plasma_matrix(options.plasma, P, tr)
		else:
			image_of=adni_landmark_tau_images({p["RID"] for p in P}, options.ucb_tau, options.image_index)
			mask=os.path.join(options.embeddings, "emb_adni_brainiac.npz") if enc!="brainiac" else None
			X, ok=ode.embeddings(os.path.join(options.embeddings, f"emb_adni_{enc}.npz"), P, image_of, "RID", mask)
			emb[enc]=(ode.embed_pcs(X, ok, tr), ok)
	return emb[enc]

for arm in options.arms.split(","):
	enc=ode.encoder_of(arm)
	E=inputs(enc)[0] if enc else np.zeros((len(P), 0), np.float32)
	t0=time.time()
	row=dict(arm=arm, seed=seed, fold=fold, ridge_pen=pen, n_img_train=int(inputs(enc)[1][tr].sum()) if enc else 0)
	if(arm.startswith("cox")):
		X={"cox_scalar": Xs, "cox_regional": Xr}.get(arm, np.c_[Xr, E])
		Xtr, Xte=ode.standardise(X[tr], X[te])
		p_=ode.CFG["cox_pen"] if arm=="cox_scalar" else pen
		if(enc):
			p_, row["ridge_cv_enc"]=ode.inner_ridge(Xtr, d[tr], e[tr], seed)
			row["ridge_pen"]=p_
		S, _=ode.cox_curves(Xtr, d[tr], e[tr], Xte, grid, p_)
	else:
		o=ode.arm_options(arm)
		m, hist, sd=ode.fit(Pn, list(tr), E[tr], Lap, K, seed, o["fb"], pen, xs, options.epochs, l1=o["l1"], l2_A=o["l2_A"], rs=ode.rate_scale(Pn, tr) if o["slope"] else None,
			rhead=o["rhead"], dmode=o["dmode"], surv=o["surv"], re=o["re"], nodiff=o["nodiff"], gmode=o["gmode"], law=law, c_cr0=ode.c_cr_init(Pn, tr, K[0]))
		S, _=ode.ode_predict(m, Pn, list(te), E[te], np.zeros((len(te), 0)), grid, slopes)
		F=ode.regional_forecasts(m, Pn, list(te), E[te], np.zeros((len(te), 0)), slopes)
		np.savez_compressed(os.path.join(save_path, f"{arm}_forecast.npz"), nodes=D["nodes"], **F)
		ode.save_model(os.path.join(save_path, f"{arm}_model.pt"), m, K, ref, pen, xs, E.shape[1], law, graph, o)
		json.dump(dict(ode.params(m), traj_sd=sd, hist=hist, contributions_test=ode.contributions(m, Pn, list(te), E), contributions_train=ode.contributions(m, Pn, list(tr), E)),
			open(os.path.join(save_path, f"{arm}_params.json"), "w"))
		if(arm in ("rm_pet", "rm_pet_re", "rm_pet_traj")):
			json.dump(ode.coverage(m, Pn, list(te), E, sd), open(os.path.join(save_path, f"{arm}_coverage.json"), "w"))
		row.update(diverged=bool(any(not np.isfinite(h["loss"]) or h.get("max_eta", -np.inf)>=8 for h in hist)), g_c=float(m.g_c), g_u=float(m.g_u), s_l1=float(m.s.abs().sum()))
	fin=bool(np.isfinite(S).all())
	row.update(ibs=ibs_train_ipcw(grid, S, d[te], e[te], d[tr], e[tr]) if fin else np.nan, c=antolini_c(grid, S, d[te], e[te]) if fin else np.nan, sec=round(time.time() - t0, 1))
	has_img=inputs(enc)[1][te] if enc else np.zeros(len(te), bool)
	np.savez_compressed(os.path.join(save_path, f"{arm}_curves.npz"), grid=grid, test=te, S=S, stage=np.array([P[i]["stage"] for i in te]), has_img=has_img)
	pd.DataFrame([row]).to_csv(os.path.join(save_path, f"{arm}_metrics.csv"), index=False)
	print(row, flush=True)
