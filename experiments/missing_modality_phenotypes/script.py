import sys

sys.path.append("../../")

import os

import numpy as np

import pandas as pd

import torch

import warnings
warnings.filterwarnings("ignore")

import autocurve.survival.ode as ode

import autocurve.mri.datasets as datasets

import autocurve.multiomics as multiomics

import argparse

parser=argparse.ArgumentParser(prog='MissingModalityPhenotypes', description='This script builds twin read-outs for every ADNI participant with at least one calibratable molecular marker. Tiers outside the twin cohort: T0b measured tau and amyloid PET; T1 measured amyloid PET, tau decoded; T2 tau and amyloid decoded from plasma pTau217 panel and / or CSF Elecsys. The decoders are vector templates scaled by linear functions of the available markers, trained on the twin participants with every sub-pattern of their markers; decoding gates per input pattern are computed on held-out twin participants', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='regional_adni.pt', action='store')
parser.add_argument('-cv', '--cv', type=str, required=True, help='twin_cv output with the rm_pet fits', action='store')
parser.add_argument('-r', '--raw_dir', type=str, required=True, help='ADNI UCB tau / amyloid, CDR and PTDEMOG tables (csv.gz)', action='store')
parser.add_argument('-p', '--plasma_csv', type=str, required=True, help='UPENN_PLASMA_FUJIREBIO_QUANTERIX.csv', action='store')
parser.add_argument('-C', '--csf_csv', type=str, required=True, help='UPENNBIOMK_ROCHE_ELECSYS.csv', action='store')
parser.add_argument('-H', '--horizon', type=float, default=2.0, action='store')
parser.add_argument('-e', '--epochs', type=int, default=2000, action='store')
parser.add_argument('-g1', '--gate_logh0', type=float, default=0.70, help='minimum correlation of the decoded with the PET twin log-hazard', action='store')
parser.add_argument('-g2', '--gate_tau', type=float, default=0.50, help='minimum R2 of the decoded mean tau (tau and volume rates kept only above it)', action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

save_path=options.save_path
log=[]
def say(s):
	print(s, flush=True)
	log.append(s)
msk=lambda k: str(int(k)) if k>=11 or k==0 else "<11"

torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 16)))
step=ode.CFG["step"]
raw=options.raw_dir
DA=torch.load(options.cohort, weights_only=False)
PA=DA["patients"]
nodes=[str(n) for n in DA["nodes"]]
R=len(nodes)
twin=np.array([int(p["RID"]) for p in PA])
TW=set(twin.tolist())
nT=len(PA)
sv=datasets.dk_columns(nodes, "SUVR")
tau=pd.read_csv(os.path.join(raw, "UCBERKELEY_TAU_6MM.csv.gz"), parse_dates=["SCANDATE"], low_memory=False)
tau=tau[(tau.TRACER=="FTP") & (tau.qc_flag>=1)].sort_values(["RID", "SCANDATE"])
amy=pd.read_csv(os.path.join(raw, "UCBERKELEY_AMY_6MM.csv.gz"), parse_dates=["SCANDATE"], low_memory=False)
amy=amy[(amy.qc_flag>=1) & amy.TRACER.isin(["FBP", "FBB"])]
amy, _=datasets.amyloid_fbp_equivalent(amy, sv)
amy=amy.sort_values(["RID", "SCANDATE"])
cdr=pd.read_csv(os.path.join(raw, "CDR.csv.gz"), parse_dates=["VISDATE"], low_memory=False).dropna(subset=["VISDATE", "CDGLOBAL"])
cdr=cdr[cdr.CDGLOBAL>=0].sort_values(["RID", "VISDATE"])
CD={int(r): (g.VISDATE.values, g.CDGLOBAL.values.astype(float)) for r, g in cdr.groupby("RID")}
dem=pd.read_csv(os.path.join(raw, "PTDEMOG.csv.gz"), low_memory=False).dropna(subset=["PTDOBYY"]).groupby("RID").first()
dem["byear"]=pd.to_datetime(dem.PTDOBYY).dt.year
pl, cs=multiomics.load_marker_tables(options.plasma_csv, options.csf_csv)

def raw_markers(rids, dates, lo, hi):
	pv=np.full((len(rids), 4), np.nan)
	cv=np.full((len(rids), 3), np.nan)
	for i, (r, t) in enumerate(zip(rids, dates)):
		v=multiomics.nearest(pl, r, t, lo, hi)
		pv[i]=v if v is not None else np.nan
		v=multiomics.nearest(cs, r, t, lo, hi)
		cv[i]=v if v is not None else np.nan
	return pv, cv

#twin (calibration) participants
lm=tau[tau.RID.isin(TW)].groupby("RID").SCANDATE.first().to_dict()
pvT, cvT=raw_markers(twin, [lm[r] for r in twin], -365, 92)
ageT=np.array([p["x_clin"][6] for p in PA], float)
say(f"twin cohort {nT}: with plasma panel {int(np.isfinite(pvT[:, 0]).sum())}, with CSF {int(np.isfinite(cvT[:, :2]).any(1).sum())}")

#new participants: tiers
rows=[]
used=set(TW)
for rid, tg in tau.groupby("RID"):#T0b
	rid=int(rid)
	if(rid in used):
		continue
	t0=tg.SCANDATE.iloc[0]
	s0=multiomics.stage_at(CD.get(rid), t0)
	if(s0 is None):
		continue
	ag=amy[amy.RID==rid]
	gap=(ag.SCANDATE - t0).dt.days
	if(not (gap.abs()<=365).any()):
		continue
	a_=ag.loc[gap.abs().idxmin()]
	c0, a0=tg.iloc[0][sv].values.astype(float) - 1, a_[sv].values.astype(float) - 1
	if(not (np.isfinite(c0).all() and np.isfinite(a0).all())):
		continue
	rows.append(dict(RID=rid, tier="T0b", t0=t0, stage=s0, c0=c0, a0=a0))
	used.add(rid)
for rid, ag in amy.groupby("RID"):#T1
	rid=int(rid)
	if(rid in used):
		continue
	pick=None
	for _, sc in ag.iterrows():
		if(multiomics.stage_at(CD.get(rid), sc.SCANDATE) is None or not np.isfinite(sc[sv].values.astype(float)).all()):
			continue
		hasp=multiomics.nearest(pl, rid, sc.SCANDATE, -365, 365) is not None or multiomics.nearest(cs, rid, sc.SCANDATE, -365, 365) is not None
		if(pick is None):
			pick=(sc, hasp)
		if(hasp):
			pick=(sc, True)
			break
	if(pick is None):
		continue
	sc=pick[0]
	rows.append(dict(RID=rid, tier="T1", t0=sc.SCANDATE, stage=multiomics.stage_at(CD.get(rid), sc.SCANDATE), c0=None, a0=sc[sv].values.astype(float) - 1))
	used.add(rid)
for rid in sorted((set(pl) | set(cs)) - used):#T2
	ts=sorted(set(list(pl[rid][0]) if rid in pl else []) | set(list(cs[rid][0]) if rid in cs else []))
	for t in ts:
		s0=multiomics.stage_at(CD.get(rid), pd.Timestamp(t))
		if(s0 is not None):
			rows.append(dict(RID=rid, tier="T2", t0=pd.Timestamp(t), stage=s0, c0=None, a0=None))
			used.add(rid)
			break
N=pd.DataFrame(rows)
N["age"]=[t.year - dem.byear.get(r, np.nan) for r, t in zip(N.RID, N.t0)]
N["female"]=[float(dem.PTGENDER.get(r, "")=="Female") if r in dem.index else np.nan for r in N.RID]
N=N[np.isfinite(N.age)].reset_index(drop=True)
pvN, cvN=raw_markers(N.RID.values, list(N.t0), -365, 365)
hasP, hasC, hasA=np.isfinite(pvN[:, 0]), np.isfinite(cvN[:, :2]).any(1), (N.tier=="T1").values
N["pattern"]=["meas" if t=="T0b" else "+".join(k for k, h in zip(["amy", "pl", "csf"], [a_, p_, c_]) if h) for t, a_, p_, c_ in zip(N.tier, hasA, hasP, hasC)]
N=N[N.pattern!=""].reset_index(drop=True)
for tier in ["T0b", "T1", "T2"]:
	x=N[N.tier==tier]
	say(f"{tier}: n {msk(len(x))}; landmark year median {int(x.t0.dt.year.median())}; patterns " + ", ".join(f"{k} {msk(v)}" for k, v in x.pattern.value_counts().items()))
pvN, cvN=raw_markers(N.RID.values, list(N.t0), -365, 365)
nN=len(N)
ageN=N.age.values.astype(float)
isb, is1, is2=[(N.tier==t).values for t in ["T0b", "T1", "T2"]]

PATS={"amy": (0, 0, 1), "amy+pl": (1, 0, 1), "amy+csf": (0, 1, 1), "amy+pl+csf": (1, 1, 1), "pl": (1, 0, 0), "csf": (0, 1, 0), "pl+csf": (1, 1, 0)}
g=np.unique(np.round(np.array([0.0, options.horizon]) / step) * step)
gate={k: [] for k in PATS}
acc=np.zeros((nN, 6))#logh0, dtau, damy, dvol, mean c0, mean a0
nwin=0
cnt=0
for seed in range(1, 6):
	for fold in range(5):
		mdl, ck=ode.load_model(os.path.join(options.cv, f"s{seed}_f{fold}", "rm_pet_model.pt"), DA["W"], DA["nodes"])
		tr, te=ode.folds(PA, seed)[fold]
		Pn=ode.transform(PA, *ck["ref"])
		r_c, r_a=ck["ref"]
		c0T=torch.tensor(np.stack([p["tau0"] for p in Pn]), dtype=torch.float32)
		a0T=torch.tensor(np.stack([p["amy0"] for p in Pn]), dtype=torch.float32)
		amT=a0T.mean(1).numpy().astype(float)
		def stats(idx):
			return dict(pl=(np.nanmean(pvT[idx], 0), np.nanstd(pvT[idx], 0) + 1e-6), cs=(np.nanmean(cvT[idx], 0), np.nanstd(cvT[idx], 0) + 1e-6),
				am=(amT[idx].mean(), amT[idx].std() + 1e-6), age=(ageT[idx].mean(), ageT[idx].std() + 1e-6))
		#gates: decoder trained on the training fold, evaluated on the test fold under every pattern mask
		f=multiomics.marker_features(pvT, cvT, amT, ageT, stats(tr))
		dc, da=multiomics.fit_missing_modality(f, c0T, a0T, np.asarray(tr), options.epochs)
		h_true=multiomics.logh0(mdl, c0T[te], a0T[te])
		for k, (sP, sC, sA) in PATS.items():
			ok=np.asarray(te)[(f["mP"][te]>=sP) & (f["mC"][te]>=sC)]
			if(not len(ok)):
				continue
			sub={q: f[q][ok] for q in ["P", "C", "A", "G"]}
			n_=len(ok)
			with torch.no_grad():
				ch=dc(multiomics.tau_inputs(sub, np.full(n_, sP), np.full(n_, sC), np.full(n_, sA)))
				ah=a0T[ok] if sA else da(multiomics.amyloid_inputs(sub, np.full(n_, sP), np.full(n_, sC)))
			pos={int(i): j for j, i in enumerate(te)}
			ht=h_true[[pos[int(i)] for i in ok]]
			gate[k].append(pd.DataFrame(dict(seed=seed, h_true=ht, h_dec=multiomics.logh0(mdl, ch, ah), t_true=c0T[ok].mean(1).numpy(), t_dec=ch.mean(1).numpy(),
				a_true=a0T[ok].mean(1).numpy(), a_dec=ah.mean(1).numpy())))
		#application decoder: all twin participants of this fit
		alli=np.arange(nT)
		s_=stats(alli)
		f=multiomics.marker_features(pvT, cvT, amT, ageT, s_)
		dc, da=multiomics.fit_missing_modality(f, c0T, a0T, alli, options.epochs)
		tr_=lambda x, r: np.maximum(np.asarray(x, float) + 1 - r, 0.)
		cN=torch.zeros(nN, R)
		aN=torch.zeros(nN, R)
		meas_a=np.where(isb | is1)[0]
		aN[meas_a]=torch.tensor(np.stack([tr_(N.a0[i], r_a) for i in meas_a]), dtype=torch.float32)
		cN[np.where(isb)[0]]=torch.tensor(np.stack([tr_(N.c0[i], r_c) for i in np.where(isb)[0]]), dtype=torch.float32)
		amN=np.where(isb | is1, aN.mean(1).numpy().astype(float), np.nan)
		fN=multiomics.marker_features(pvN, cvN, amN, ageN, s_)
		nwin+=fN["nwin"]
		with torch.no_grad():
			dec=np.where(is1 | is2)[0]
			sub={q: fN[q][dec] for q in ["P", "C", "A", "G"]}
			cN[dec]=dc(multiomics.tau_inputs(sub, fN["mP"][dec], fN["mC"][dec], fN["mA"][dec]))
			d2=np.where(is2)[0]
			sub={q: fN[q][d2] for q in ["P", "C", "A", "G"]}
			aN[d2]=da(multiomics.amyloid_inputs(sub, fN["mP"][d2], fN["mC"][d2]))
		sim=multiomics.simulated_change(mdl, cN, aN, g)
		acc+=np.c_[multiomics.logh0(mdl, cN, aN), sim, cN.mean(1).numpy(), aN.mean(1).numpy()]
		cnt+=1
		say(f"s{seed}_f{fold} done; simulations failed: {msk(int(np.isnan(sim).any(1).sum()))}")
acc/=cnt

G=[]
for k, L in gate.items():
	D=pd.concat(L)
	per_seed=lambda fn: float(np.mean([fn(x) for _, x in D.groupby("seed")]))
	r2=lambda t, p: 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()
	G.append(dict(pattern=k, n_heldout=int(len(D) / 5), r_logh0=per_seed(lambda x: np.corrcoef(x.h_true, x.h_dec)[0, 1]), r2_mean_tau=per_seed(lambda x: r2(x.t_true, x.t_dec)),
		r2_mean_amy=per_seed(lambda x: r2(x.a_true, x.a_dec)) if "amy" not in k else np.nan))
G=pd.DataFrame(G)
G["G1"]=G.r_logh0>=options.gate_logh0
G["G2"]=G.r2_mean_tau>=options.gate_tau
G.to_csv(os.path.join(save_path, "gates.csv"), index=False)
say(G.round(3).to_string(index=False))
g1=dict(zip(G.pattern, G.G1))
g2=dict(zip(G.pattern, G.G2))
g1["meas"]=g2["meas"]=True
O=N[["RID", "tier", "pattern", "stage", "age", "female"]].copy()
O["landmark"]=N.t0.dt.strftime("%Y-%m-%d")
for j, c in enumerate(["logh0", "dtau", "damy", "dvol", "mean_c0", "mean_a0"]):
	O[c]=acc[:, j]
O["G1"]=O.pattern.map(g1)
O["G2"]=O.pattern.map(g2)
O.to_csv(os.path.join(save_path, "mm_pheno_rid.tsv"), sep="\t", index=False)
say(f"predictor values winsorised at 3 SD (summed over the fits): {nwin}; mean per fit {nwin / cnt:.1f}")
say(f"new participants {nN}: pass G1 {int(O.G1.sum())}, pass G1 and G2 {int((O.G1 & O.G2).sum())}; fits averaged {cnt}")
open(os.path.join(save_path, "cohort.txt"), "w").write("\n".join(log) + "\n")
