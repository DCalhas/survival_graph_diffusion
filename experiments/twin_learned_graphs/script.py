import sys

sys.path.append("../../")

import os

import json

import numpy as np

import pandas as pd

import torch

from scipy import stats

import warnings
warnings.filterwarnings("ignore")

import autocurve.survival.ode as ode

from autocurve.survival.eval import antolini_c, ibs_train_ipcw, nb25, N_TEST_OVER_TRAIN

import argparse

parser=argparse.ArgumentParser(prog='TwinLearnedGraphs', description='This script contrasts the learned-graph arms rm_<enc>_geig / rm_<enc>_gfull / rm_<enc>_gfullw with their base rm_<enc> (enc in brainiac, medsiglip). ADNI: per (seed, fold) participant-level forecast MAE (tau, volume, amyloid), CDR 0.5 C-index and IBS, matched-fold differences with the Nadeau-Bengio test, TOST equivalence at a margin of 1% of the base MAE and a participant sign-flip test, Holm over the 6 comparisons. NACC: point estimates, participant-bootstrap 95% CI and sign-flip test of the MAE difference. Diverged fits are excluded and counted. Also writes the forecasting table (every arm plus the no-change and population-trend baselines; ADNI mean +- SD over seeds of the fold means, NACC estimate +- bootstrap 95% CI half-width)', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='folder with regional_adni.pt and regional_nacc.pt', action='store')
parser.add_argument('-cv', '--cv', type=str, required=True, help='twin_cv output of rm_<enc> and the learned-graph arms', action='store')
parser.add_argument('-n', '--nacc', type=str, required=True, help='twin_nacc output of rm_<enc> and the learned-graph arms', action='store')
parser.add_argument('-r', '--ref_cv', type=str, required=True, help='twin_cv output of rm_pet (table row)', action='store')
parser.add_argument('-rn', '--ref_nacc', type=str, required=True, help='twin_nacc output of rm_pet (table row)', action='store')
parser.add_argument('-m', '--margin', type=float, default=0.01, help='TOST equivalence margin, fraction of the base MAE', action='store')
parser.add_argument('-B', '--permutations', type=int, default=10000, help='sign flips', action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

ENCS, ARMS=["brainiac", "medsiglip"], ["geig", "gfull", "gfullw"]

PA=torch.load(os.path.join(options.cohort, "regional_adni.pt"), weights_only=False)["patients"]
PN=torch.load(os.path.join(options.cohort, "regional_nacc.pt"), weights_only=False)["patients"]
d, e=ode.durations(PA)
st=np.array([p["stage"] for p in PA])
dN, eN=ode.durations(PN)
stN=np.array([p["stage"] for p in PN])

def tost_nb(d, margin):
	"""Two one-sided Nadeau-Bengio corrected t-tests of |mean d| < margin, returns p_TOST."""
	d=np.asarray(d, float)
	d=d[np.isfinite(d)]
	J=len(d)
	se=np.sqrt((1. / J + N_TEST_OVER_TRAIN) * d.var(ddof=1))
	if(se==0):
		return 0. if abs(d.mean())<margin else 1.
	return float(max(stats.t.sf((d.mean() + margin) / se, J - 1), stats.t.cdf((d.mean() - margin) / se, J - 1)))

def signflip(x, rng):
	"""Sign-flip permutation of the participant mean difference: (two-sided p, one-sided p for arm better = negative)."""
	x=np.asarray(x, float)
	x=x[np.isfinite(x)]
	obs=x.mean()
	null=(rng.choice([-1., 1.], size=(options.permutations, len(x))) * x).mean(1)
	return float((1 + np.sum(np.abs(null)>=abs(obs))) / (options.permutations + 1)), float((1 + np.sum(null<=obs)) / (options.permutations + 1))

def holm(ps):
	ps=np.asarray(ps, float)
	o=np.argsort(ps)
	adj=np.empty_like(ps)
	run=0.
	for r, i in enumerate(o):
		run=max(run, min(1., (len(ps) - r) * ps[i]))
		adj[i]=run
	return adj

def diverged(metrics_csv):
	return bool(pd.read_csv(metrics_csv).diverged.iloc[0])

def participant_delta(arm, base, mod):
	"""Out-of-fold participant MAE difference (arm - base), averaged over the seeds where both folds exist and did not diverge."""
	per={}
	for s in range(1, 6):
		for k in range(5):
			fa, fb=(os.path.join(options.cv, f"s{s}_f{k}", f"{x}_forecast.npz") for x in (arm, base))
			ok=all(os.path.exists(f) and os.path.exists(f.replace("_forecast.npz", "_metrics.csv")) and not diverged(f.replace("_forecast.npz", "_metrics.csv")) for f in (fa, fb))
			if(not ok):
				continue
			mae=[]
			for f in (fa, fb):
				F=np.load(f, allow_pickle=True)
				err=np.nanmean(np.abs(F["model"] - F["obs"]), 1)
				m=F["mod"]==mod
				mae.append(pd.Series(err[m]).groupby(F["rid"][m]).mean())
			dd=(mae[0] - mae[1]).dropna()
			for rid, v in dd.items():
				per.setdefault(rid, []).append(v)
	return np.array([np.mean(v) for v in per.values()])

def fold(arm, s, k):
	base=os.path.join(options.cv, f"s{s}_f{k}", arm)
	if(not all(os.path.exists(base + x) for x in ["_curves.npz", "_forecast.npz", "_metrics.csv"])):
		return None
	if(diverged(base + "_metrics.csv")):
		return "diverged"
	tr, te=ode.folds(PA, s)[k]
	m05=st[te]==0.5
	Z=np.load(base + "_curves.npz")
	F=np.load(base + "_forecast.npz", allow_pickle=True)
	err=np.nanmean(np.abs(F["model"] - F["obs"]), 1)
	r={f"mae_{mod}": float(pd.Series(err[F["mod"]==mod]).groupby(F["rid"][F["mod"]==mod]).mean().mean()) for mod in ["tau", "vol", "amy"]}
	r.update(c05=antolini_c(Z["grid"], Z["S"][:, m05], d[te][m05], e[te][m05]), ibs05=ibs_train_ipcw(Z["grid"], Z["S"][:, m05], d[te][m05], e[te][m05], d[tr], e[tr]))
	return r

def nacc(arm):
	base=os.path.join(options.nacc, f"{arm}_s1")
	if(not os.path.exists(base + "_metrics.csv")):
		return None, None
	if(diverged(base + "_metrics.csv")):
		return "diverged", None
	Z=np.load(base + "_curves.npz")
	F=pd.read_csv(base + "_forecast.csv")
	m05=stN==0.5
	r={f"mae_{mod}": float(h.groupby("id").model.mean().mean()) for mod, h in F.groupby("mod")}
	r.update(c05=antolini_c(Z["grid"], Z["S"][:, m05], dN[m05], eN[m05]), ibs05=ibs_train_ipcw(Z["grid"], Z["S"][:, m05], dN[m05], eN[m05], dN[m05], eN[m05]))
	return r, F.groupby(["mod", "id"]).model.mean()

out={}
for enc in ENCS:
	b=f"rm_{enc}"
	RB={(s, k): fold(b, s, k) for s in range(1, 6) for k in range(5)}
	nb_, nbF=nacc(b)
	for g in ARMS:
		a=f"rm_{enc}_{g}"
		R={(s, k): fold(a, s, k) for s in range(1, 6) for k in range(5)}
		ok=[sk for sk in R if isinstance(R[sk], dict) and isinstance(RB[sk], dict)]
		res=dict(folds_done=sum(v is not None for v in R.values()), diverged=sum(v=="diverged" for v in R.values()), matched_folds=len(ok))
		for q in ["mae_tau", "mae_vol", "mae_amy", "c05", "ibs05"]:
			dd=np.array([R[sk][q] - RB[sk][q] for sk in ok])
			if(len(dd)):
				res[q]=dict(arm=float(np.mean([R[sk][q] for sk in ok])), base=float(np.mean([RB[sk][q] for sk in ok])), delta=float(dd.mean()),
					delta_pct=float(100 * dd.mean() / np.mean([RB[sk][q] for sk in ok])), arm_better_folds=int(np.sum(dd<0) if q!="c05" else np.sum(dd>0)),
					nb_p=float(nb25(dd)) if len(dd)==25 else None)
		na, naF=nacc(a)
		if(isinstance(na, dict) and isinstance(nb_, dict)):
			res["nacc"]={q: dict(arm=na[q], base=nb_[q], delta=na[q] - nb_[q]) for q in na if q in nb_}
			rng=np.random.default_rng(0)
			for mod in ["tau", "vol"]:
				x=(naF.loc[mod] - nbF.loc[mod]).dropna().values
				bs=[rng.choice(x, len(x)).mean() for _ in range(1000)]
				res["nacc"][f"mae_{mod}"].update(ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n_participants=int(len(x)) if len(x)>=11 else "<11")
		else:
			res["nacc"]=na
		rng=np.random.default_rng(17)
		for mod in ["tau", "amy", "vol"]:
			q=f"mae_{mod}"
			if(q in res and res["matched_folds"]==25):
				dd=np.array([R[sk][q] - RB[sk][q] for sk in ok])
				res[q]["tost_p"]=tost_nb(dd, options.margin * res[q]["base"])
				res[q]["tost_margin"]=options.margin * res[q]["base"]
			x=participant_delta(a, b, mod)
			if(len(x)>=11):
				p2, p1=signflip(x, rng)
				res.setdefault(q, {}).update(signflip_n=int(len(x)), signflip_mean=float(x.mean()), signflip_p=p2, signflip_p_better=p1)
			if(isinstance(res.get("nacc"), dict) and q in res["nacc"]):
				x=(naF.loc[mod] - nbF.loc[mod]).dropna().values
				if(len(x)>=11):
					p2, p1=signflip(x, rng)
					res["nacc"][q].update(signflip_p=p2, signflip_p_better=p1)
		out[a]=res
#Holm over the 6 comparisons, per modality and test
for mod in ["tau", "amy", "vol"]:
	q=f"mae_{mod}"
	arms=[a for a in out if isinstance(out[a].get(q), dict)]
	for key in ["nb_p", "tost_p", "signflip_p"]:
		have=[a for a in arms if out[a][q].get(key) is not None]
		if(have):
			for a, v in zip(have, holm([out[a][q][key] for a in have])):
				out[a][q][key + "_holm"]=float(v)
json.dump(out, open(os.path.join(options.save_path, "learned_graphs.json"), "w"), indent=1, default=float)

#forecasting table
def fold_mae(arm, s, k, col, cv):
	"""Participant-level MAE per modality for one (seed, fold), col = model | persistence | pop_slope."""
	f=os.path.join(cv, f"s{s}_f{k}", f"{arm}_forecast.npz")
	if(not (os.path.exists(f) and os.path.exists(f.replace("_forecast.npz", "_metrics.csv"))) or diverged(f.replace("_forecast.npz", "_metrics.csv"))):
		return None
	F=np.load(f, allow_pickle=True)
	err=np.nanmean(np.abs(F[col] - F["obs"]), 1)
	return {mod: float(pd.Series(err[F["mod"]==mod]).groupby(F["rid"][F["mod"]==mod]).mean().mean()) for mod in ["tau", "amy", "vol"]}

def nacc_mae(arm, col, na):
	f=os.path.join(na, f"{arm}_s1_forecast.csv")
	if(not (os.path.exists(f) and os.path.exists(f.replace("_forecast.csv", "_metrics.csv"))) or diverged(f.replace("_forecast.csv", "_metrics.csv"))):
		return None
	F=pd.read_csv(f)
	rng=np.random.default_rng(0)
	r={}
	for mod, h in F.groupby("mod"):
		x=h.groupby("id")[col].mean().values
		bs=[rng.choice(x, len(x)).mean() for _ in range(1000)]
		r[mod]=(float(x.mean()), float((np.percentile(bs, 97.5) - np.percentile(bs, 2.5)) / 2))
	return r

def fmt(v, e, d=4):
	if(not np.isfinite(v)):
		return "--"
	return f"{v:.{d}f} $\\pm$ {e:.{d}f}" if np.isfinite(e) else f"{v:.{d}f}"

LAB={"brainiac": "BrainIAC", "medsiglip": "MedSigLIP"}
rows=[("No change (persistence)", f"rm_{ENCS[0]}", "persistence"), ("Population trend", f"rm_{ENCS[0]}", "pop_slope"), ("ODE, population rates (PET only)", "rm_pet", "model")]
for enc in ENCS:
	rows+=[(f"ODE + {LAB[enc]} rates", f"rm_{enc}", "model"), (f"ODE + {LAB[enc]} rates + learned spectrum", f"rm_{enc}_geig", "model"),
		(f"ODE + {LAB[enc]} rates + learned graph", f"rm_{enc}_gfull", "model"), (f"ODE + {LAB[enc]} rates + learned graph (weak prior)", f"rm_{enc}_gfullw", "model")]
DIRS={"rm_pet": (options.ref_cv, options.ref_nacc)}
T=[]
for name, arm, col in rows:
	cv, na=DIRS.get(arm, (options.cv, options.nacc))
	r=dict(model=name, arm=arm, source=col)
	per={mod: [] for mod in ["tau", "amy", "vol"]}
	nf=0
	for s in range(1, 6):
		fm=[fold_mae(arm, s, k, col, cv) for k in range(5)]
		fm=[x for x in fm if x]
		nf+=len(fm)
		if(fm):
			for mod in per:
				per[mod].append(np.mean([x[mod] for x in fm]))
	for mod in per:
		r[f"adni_{mod}"]=float(np.mean(per[mod])) if per[mod] else np.nan
		r[f"adni_{mod}_sd"]=float(np.std(per[mod], ddof=1)) if len(per[mod])>1 else np.nan
	r["adni_folds"]=nf
	nm=nacc_mae(arm, col, na)
	for mod in ["tau", "amy", "vol"]:
		r[f"nacc_{mod}"], r[f"nacc_{mod}_hw"]=nm[mod] if nm and mod in nm else (np.nan, np.nan)
	T.append(r)
T=pd.DataFrame(T)
T.to_csv(os.path.join(options.save_path, "learned_graphs_forecast_table.csv"), index=False)
L=["\\begin{tabular}{lccc|ccc}", "\\hline\\hline", " & \\multicolumn{3}{c|}{ADNI (CV), MAE $\\downarrow$} & \\multicolumn{3}{c}{NACC, MAE $\\downarrow$} \\\\",
	"Model & tau & amyloid & volume & tau & amyloid & volume \\\\", "\\hline"]
for _, r in T.iterrows():
	L.append(f"{r.model} & " + " & ".join(fmt(r[f'adni_{m}'], r[f'adni_{m}_sd']) for m in ["tau", "amy", "vol"]) + " & " + " & ".join(fmt(r[f'nacc_{m}'], r[f'nacc_{m}_hw']) for m in ["tau", "amy", "vol"]) + " \\\\")
	if(r.source=="pop_slope" or r.arm=="rm_pet"):
		L.append("\\hline")
L+=["\\hline\\hline", "\\end{tabular}"]
open(os.path.join(options.save_path, "learned_graphs_forecast_table.tex"), "w").write("\n".join(L) + "\n")

print(T[["model", "adni_folds", "adni_tau", "adni_amy", "adni_vol", "nacc_tau", "nacc_amy", "nacc_vol"]].round(5).to_string(index=False))
for a, r in out.items():
	print(a, "folds", r["folds_done"], "div", r["diverged"], "matched", r["matched_folds"])
	for q in ["mae_tau", "mae_amy", "mae_vol", "c05", "ibs05"]:
		if(q in r and "arm" in r[q]):
			v=r[q]
			print(f"  ADNI {q}: arm {v.get('arm', float('nan')):.5f} base {v.get('base', float('nan')):.5f} delta {v.get('delta', float('nan')):+.5f} ({v.get('delta_pct', float('nan')):+.2f} %) better {v.get('arm_better_folds')}/{r['matched_folds']} NB p {v.get('nb_p')} (Holm {v.get('nb_p_holm')}) | TOST p {v.get('tost_p')} (Holm {v.get('tost_p_holm')}) | sign-flip n {v.get('signflip_n')} p {v.get('signflip_p')} (Holm {v.get('signflip_p_holm')})")
	if(isinstance(r.get("nacc"), dict)):
		for q in ["mae_tau", "mae_vol", "c05", "ibs05"]:
			v=r["nacc"].get(q)
			if(v):
				print(f"  NACC {q}: arm {v['arm']:.5f} base {v['base']:.5f} delta {v['delta']:+.5f}" + (f" CI [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}]" if "ci95" in v else ""))
