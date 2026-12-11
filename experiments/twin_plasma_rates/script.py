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

parser=argparse.ArgumentParser(prog='TwinPlasmaRates', description='This script contrasts plasma-conditioned rates and graphs: rm_plasma - rm_pet and rm_plasma_geig / rm_plasma_gfull / rm_plasma_gfullw - rm_plasma. Tau, amyloid and volume forecast MAE in all participants and in the plasma subset (participants with a landmark plasma sample), CDR 0.5 C-index and IBS, Nadeau-Bengio test over 25 matched folds, TOST at a margin of 1% of the base MAE, participant sign-flip test, Holm over the 4 contrasts per modality, metric set and test, NACC point estimates. Also writes the forecasting table (all, plasma subset, NACC)', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='folder with regional_adni.pt, regional_nacc.pt and plasma_landmark_adni.csv', action='store')
parser.add_argument('-cv', '--cv', type=str, required=True, help='twin_cv output of rm_pet, rm_plasma and the plasma learned-graph arms', action='store')
parser.add_argument('-n', '--nacc', type=str, required=True, help='twin_nacc output of the same arms', action='store')
parser.add_argument('-m', '--margin', type=float, default=0.01, help='TOST equivalence margin, fraction of the base MAE', action='store')
parser.add_argument('-B', '--permutations', type=int, default=10000, help='sign flips', action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

COMP=[("rm_plasma", "rm_pet"), ("rm_plasma_geig", "rm_plasma"), ("rm_plasma_gfull", "rm_plasma"), ("rm_plasma_gfullw", "rm_plasma")]
MODS=["tau", "amy", "vol"]

PA=torch.load(os.path.join(options.cohort, "regional_adni.pt"), weights_only=False)["patients"]
PN=torch.load(os.path.join(options.cohort, "regional_nacc.pt"), weights_only=False)["patients"]
d, e=ode.durations(PA)
st=np.array([p["stage"] for p in PA])
dN, eN=ode.durations(PN)
stN=np.array([p["stage"] for p in PN])
PLASMA=set(pd.read_csv(os.path.join(options.cohort, "plasma_landmark_adni.csv")).RID.astype(int))

def tost_nb(dd, margin):
	"""Two one-sided Nadeau-Bengio corrected t-tests of |mean dd| < margin, returns p_TOST."""
	dd=np.asarray(dd, float)
	dd=dd[np.isfinite(dd)]
	J=len(dd)
	se=np.sqrt((1. / J + N_TEST_OVER_TRAIN) * dd.var(ddof=1))
	if(se==0 and abs(dd.mean())<margin):
		return 0.
	return float(max(stats.t.sf((dd.mean() + margin) / se, J - 1), stats.t.cdf((dd.mean() - margin) / se, J - 1)))

def signflip(x, rng):
	"""Two-sided sign-flip permutation p of the participant mean difference."""
	x=np.asarray(x, float)
	x=x[np.isfinite(x)]
	null=(rng.choice([-1., 1.], size=(options.permutations, len(x))) * x).mean(1)
	return float((1 + np.sum(np.abs(null)>=abs(x.mean()))) / (options.permutations + 1))

def holm(ps):
	ps=np.asarray(ps, float)
	o=np.argsort(ps)
	adj=np.empty_like(ps)
	run=0.
	for r, i in enumerate(o):
		run=max(run, min(1., (len(ps) - r) * ps[i]))
		adj[i]=run
	return adj

def ok(arm, s, k):
	m=os.path.join(options.cv, f"s{s}_f{k}", f"{arm}_metrics.csv")
	return os.path.exists(m) and os.path.exists(m.replace("_metrics.csv", "_forecast.npz")) and not bool(pd.read_csv(m).diverged.iloc[0])

def per_rid(arm, s, k, col="model"):
	F=np.load(os.path.join(options.cv, f"s{s}_f{k}", f"{arm}_forecast.npz"), allow_pickle=True)
	err=np.nanmean(np.abs(F[col] - F["obs"]), 1)
	return {mod: pd.Series(err[F["mod"]==mod]).groupby(F["rid"][F["mod"]==mod]).mean() for mod in MODS}

def fold(arm, s, k):
	if(not ok(arm, s, k)):
		return None
	tr, te=ode.folds(PA, s)[k]
	m05=st[te]==0.5
	R=per_rid(arm, s, k)
	Z=np.load(os.path.join(options.cv, f"s{s}_f{k}", f"{arm}_curves.npz"))
	r={f"mae_{mod}": float(R[mod].mean()) for mod in MODS}
	r.update({f"mae_{mod}_plasma": float(R[mod][R[mod].index.isin(PLASMA)].mean()) for mod in MODS})
	r.update(c05=antolini_c(Z["grid"], Z["S"][:, m05], d[te][m05], e[te][m05]), ibs05=ibs_train_ipcw(Z["grid"], Z["S"][:, m05], d[te][m05], e[te][m05], d[tr], e[tr]))
	return r

def participant_delta(a, b, mod, subset):
	per={}
	for s in range(1, 6):
		for k in range(5):
			if(ok(a, s, k) and ok(b, s, k)):
				x=(per_rid(a, s, k)[mod] - per_rid(b, s, k)[mod]).dropna()
				for rid, v in x.items():
					if(not subset or rid in PLASMA):
						per.setdefault(rid, []).append(v)
	return np.array([np.mean(v) for v in per.values()])

def nacc(arm):
	b=os.path.join(options.nacc, f"{arm}_s1")
	if(not os.path.exists(b + "_metrics.csv") or bool(pd.read_csv(b + "_metrics.csv").diverged.iloc[0])):
		return None
	Z=np.load(b + "_curves.npz")
	F=pd.read_csv(b + "_forecast.csv")
	m05=stN==0.5
	r={f"mae_{mod}": float(h.groupby("id").model.mean().mean()) for mod, h in F.groupby("mod")}
	r.update(c05=antolini_c(Z["grid"], Z["S"][:, m05], dN[m05], eN[m05]), ibs05=ibs_train_ipcw(Z["grid"], Z["S"][:, m05], dN[m05], eN[m05], dN[m05], eN[m05]))
	return r

arms=sorted({x for c in COMP for x in c})
RES={a: {(s, k): fold(a, s, k) for s in range(1, 6) for k in range(5)} for a in arms}
rng=np.random.default_rng(18)
out={}
for a, b in COMP:
	okf=[sk for sk in RES[a] if RES[a][sk] and RES[b][sk]]
	res=dict(matched_folds=len(okf), folds_done=sum(v is not None for v in RES[a].values()))
	for q in [f"mae_{m}" for m in MODS] + [f"mae_{m}_plasma" for m in MODS] + ["c05", "ibs05"]:
		if(not okf):
			continue
		dd=np.array([RES[a][sk][q] - RES[b][sk][q] for sk in okf])
		base=float(np.mean([RES[b][sk][q] for sk in okf]))
		v=dict(arm=float(np.mean([RES[a][sk][q] for sk in okf])), base=base, delta=float(dd.mean()), delta_pct=float(100 * dd.mean() / base),
			nb_p=float(nb25(dd)) if len(dd)==25 else None)
		if(q.startswith("mae") and len(dd)==25):
			v["tost_p"]=tost_nb(dd, options.margin * base)
		if(q.startswith("mae")):
			mod=q.split("_")[1]
			x=participant_delta(a, b, mod, q.endswith("plasma"))
			if(len(x)>=11):
				v.update(signflip_n=int(len(x)), signflip_p=signflip(x, rng))
		res[q]=v
	na, nb_=nacc(a), nacc(b)
	res["nacc"]={q: dict(arm=na[q], base=nb_[q], delta=na[q] - nb_[q]) for q in na if q in nb_} if na and nb_ else None
	out[f"{a} - {b}"]=res
for q in [f"mae_{m}" for m in MODS] + [f"mae_{m}_plasma" for m in MODS]:
	for key in ["nb_p", "tost_p", "signflip_p"]:
		have=[c for c in out if isinstance(out[c].get(q), dict) and out[c][q].get(key) is not None]
		for c, v in zip(have, holm([out[c][q][key] for c in have]) if have else []):
			out[c][q][key + "_holm"]=float(v)
json.dump(out, open(os.path.join(options.save_path, "plasma_rates.json"), "w"), indent=1, default=float)

#forecasting table: baselines from the rm_pet forecasts (model independent), then every arm, ADNI mean +- SD over seeds, NACC point estimate
def fmt(v, e):
	if(not np.isfinite(v)):
		return "--"
	return f"{v:.4f} $\\pm$ {e:.4f}" if np.isfinite(e) else f"{v:.4f}"

rows=[("No change (persistence)", "rm_pet", "persistence"), ("Population trend", "rm_pet", "pop_slope"), ("ODE, population rates (PET only)", "rm_pet", "model"),
	("ODE + plasma rates", "rm_plasma", "model"), ("... + learned spectrum", "rm_plasma_geig", "model"), ("... + learned graph", "rm_plasma_gfull", "model"),
	("... + learned graph (weak prior)", "rm_plasma_gfullw", "model")]
T=[]
for name, arm, col in rows:
	r=dict(model=name, arm=arm, source=col)
	for sub in ["all", "plasma"]:
		for mod in MODS:
			seeds=[]
			for s in range(1, 6):
				fm=[per_rid(arm, s, k, col)[mod] for k in range(5) if ok(arm, s, k)]
				if(fm):
					x=pd.concat(fm)
					seeds.append(float((x[x.index.isin(PLASMA)] if sub=="plasma" else x).mean()))
			r[f"adni_{sub}_{mod}"]=float(np.mean(seeds)) if seeds else np.nan
			r[f"adni_{sub}_{mod}_sd"]=float(np.std(seeds, ddof=1)) if len(seeds)>1 else np.nan
	f=os.path.join(options.nacc, f"{arm}_s1_forecast.csv")
	if(os.path.exists(f)):
		F=pd.read_csv(f)
		for mod, h in F.groupby("mod"):
			r[f"nacc_{mod}"]=float(h.groupby("id")[col].mean().mean())
	T.append(r)
T=pd.DataFrame(T)
T.to_csv(os.path.join(options.save_path, "plasma_rates_forecast_table.csv"), index=False)
L=["\\begin{tabular}{lccc|ccc|ccc}", "\\hline\\hline", " & \\multicolumn{3}{c|}{ADNI, all} & \\multicolumn{3}{c|}{ADNI, with plasma} & \\multicolumn{3}{c}{NACC} \\\\",
	"Model & \\tauprotein{} & \\amyloid{} & volume & \\tauprotein{} & \\amyloid{} & volume & \\tauprotein{} & \\amyloid{} & volume \\\\", "\\hline"]
for _, r in T.iterrows():
	L.append(f"{r.model} & " + " & ".join(fmt(r[f'adni_all_{m}'], r[f'adni_all_{m}_sd']) for m in MODS) + " & " + " & ".join(fmt(r[f'adni_plasma_{m}'], r[f'adni_plasma_{m}_sd']) for m in MODS)
		+ " & " + " & ".join(fmt(r.get(f'nacc_{m}', np.nan), np.nan) for m in MODS) + " \\\\")
L+=["\\hline\\hline", "\\end{tabular}"]
open(os.path.join(options.save_path, "plasma_rates_forecast_table.tex"), "w").write("\n".join(L) + "\n")

for c, r in out.items():
	print(c, "matched", r["matched_folds"])
	for q in ["mae_tau", "mae_tau_plasma", "mae_vol_plasma", "c05"]:
		if(q in r):
			v=r[q]
			print(f"  {q}: delta {v['delta_pct']:+.3f} % NB {v.get('nb_p')} TOST {v.get('tost_p')} signflip {v.get('signflip_p')}")
