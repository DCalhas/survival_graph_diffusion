import sys

sys.path.append("../../")

import os

import numpy as np

import pandas as pd

import torch

from torch.nn.functional import softplus

import warnings
warnings.filterwarnings("ignore")

import autocurve.survival.ode as ode

import autocurve.multiomics as multiomics

import argparse

parser=argparse.ArgumentParser(prog='PlasmaFeedback', description='This script tests plasma -> brain feedback on one cross-validation fold: the plasma compartment joins the frozen rate-map ODE and plasma pTau217 / Ab42/40 pace tau diffusion, tau growth and amyloid growth (ZERO arm: feedback fixed at 0, reproduces the frozen model; FREE arm: feedback strengths trained). Training loss tau MSE + 0.2 plasma MSE; held-out tau, amyloid, volume MAE and plasma MSE', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='regional_adni.pt', action='store')
parser.add_argument('-cv', '--cv', type=str, required=True, help='twin_cv output with the frozen rm_pet fits', action='store')
parser.add_argument('-p', '--plasma_csv', type=str, required=True, action='store')
parser.add_argument('-U', '--ucb_tau', type=str, required=True, action='store')
parser.add_argument('-f', '--fold', type=int, default=0, action='store')
parser.add_argument('-s', '--seed', type=int, default=1, action='store')
parser.add_argument('-m', '--method', type=str, default="dopri5", choices=["dopri5", "rk4"], action='store')
parser.add_argument('-e', '--epochs', type=int, default=150, action='store')
parser.add_argument('-T', '--tmax', type=float, default=9.5, action='store')
parser.add_argument('-ms', '--max_steps', type=int, default=2 ** 31 - 1, help='step cap of the adaptive solver', action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

fold=options.fold
seed=options.seed
method=options.method
tmax=options.tmax
save_path=options.save_path
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
step=ode.CFG["step"]

DA=torch.load(options.cohort, weights_only=False)
PA=DA["patients"]
rids=np.array([int(p["RID"]) for p in PA])
V=multiomics.load_plasma(options.plasma_csv, options.ucb_tau, set(rids.tolist()), tmax)
g=np.round(np.arange(0.0, tmax + step / 2, step) / step) * step
tr, te=ode.folds(PA, seed)[fold]
fdir=os.path.join(options.cv, f"s{seed}_f{fold}")
mdl, ck=ode.load_model(os.path.join(fdir, "rm_pet_model.pt"), DA["W"], DA["nodes"])
R=mdl.R
Pn=ode.transform(PA, *ck["ref"])

def plasma_pack(idx, means=None, sds=None):
	Z, means, sds=multiomics.stand(V, [int(rids[i]) for i in idx], means, sds)
	P0=torch.zeros(len(idx), 4)
	bi, gi, zz, mm=[], [], [], []
	for b_, i in enumerate(idx):
		if(int(rids[i]) not in Z):
			continue
		t, z, mk=Z[int(rids[i])]
		pre=t<=0.25
		if(pre.any()):
			j=np.argmax(t[pre])
			P0[b_]=torch.tensor(z[pre][j] * mk[pre][j])
		for j in np.where((t>0.25) & (t<=tmax))[0]:
			bi.append(b_)
			gi.append(int(np.argmin(np.abs(g - t[j]))))
			zz.append(z[j])
			mm.append(mk[j])
	pt=(torch.tensor(bi, dtype=torch.long), torch.tensor(gi, dtype=torch.long), torch.tensor(np.stack(zz), dtype=torch.float32) if zz else torch.zeros(0, 4),
		torch.tensor(np.stack(mm), dtype=torch.float32) if mm else torch.zeros(0, 4))
	return P0, pt, means, sds

P0_tr, pt_tr, means, sds=plasma_pack(tr)
P0_te, pt_te, _, _=plasma_pack(te, means, sds)
tg_tr=multiomics.image_targets(Pn, tr, g, tmax)
tg_te=multiomics.image_targets(Pn, te, g, tmax)
res=dict(fold=fold, n_tr=len(tr), n_te=len(te), n_tau_te=len(tg_te["tau"][0]), n_plasma_te=int(pt_te[3].sum()))
fz=os.path.join(fdir, "rm_pet_forecast.npz")
if(os.path.exists(fz)):#the frozen model's stored forecast of the same fold
	F=np.load(fz, allow_pickle=True)
	k=F["mod"]=="tau"
	res["paper_tau_mae"]=float(np.mean(np.abs(np.stack(F["model"][k]).astype(float) - np.stack(F["obs"][k]).astype(float))))
for arm in ["zero", "free"]:
	torch.manual_seed(0)
	fb=multiomics.PlasmaFeedback(mdl)
	fb.free_deltas=(arm=="free")
	params=[p for nm, p in fb.named_parameters() if fb.free_deltas or nm!="rawd"]
	opt=torch.optim.Adam(params, lr=0.03)
	if(arm=="zero"):#reproduction of the frozen model
		with torch.no_grad():
			Yc=multiomics.solve_feedback(fb, Pn, te[:20], g, torch.zeros(20, 4), method, options.max_steps)
			Yb=ode.simulate(mdl, Pn, te[:20], np.zeros((len(Pn), 0), np.float32), g, method="rk4")
			sd=float((Yc[:, :, :3 * R] - Yb[:, :, :3 * R]).abs().max())
			res["sanity_absdiff"]=sd
			res["method"]=method
			assert sd<(1e-4 if method=="rk4" else 5e-3), f"sanity failed {sd}"
	for ep in range(options.epochs):
		opt.zero_grad()
		Y=multiomics.solve_feedback(fb, Pn, tr, g, P0_tr, method, options.max_steps)
		(multiomics.image_error(Y, tg_tr, "tau", R) + 0.2 * multiomics.plasma_error(Y, pt_tr, R)).backward()
		opt.step()
	with torch.no_grad():
		Y=multiomics.solve_feedback(fb, Pn, te, g, P0_te, method, options.max_steps)
		res.update({f"tau_mae_{arm}": float(multiomics.image_error(Y, tg_te, "tau", R, mae=True, clip=True)), f"tau_mse_{arm}": float(multiomics.image_error(Y, tg_te, "tau", R)),
			f"amy_mae_{arm}": float(multiomics.image_error(Y, tg_te, "amy", R, mae=True, clip=True)), f"vol_mae_{arm}": float(multiomics.image_error(Y, tg_te, "vol", R, mae=True)),
			f"plasma_mse_{arm}": float(multiomics.plasma_error(Y, pt_te, R))})
	if(arm=="free"):
		dk, dc_, da_=softplus(fb.rawd).detach().numpy()
		res.update(dict(delta_kappa=float(dk), delta_c=float(dc_), delta_a=float(da_)))
	res[f"gamma_{arm}"]=float(fb.gamma)
	torch.save(fb.state_dict(), os.path.join(save_path, f"fb_{arm}_f{fold}.pt"))
pd.DataFrame([res]).to_csv(os.path.join(save_path, f"fb_fold{fold}.csv"), index=False)
print(res, flush=True)
