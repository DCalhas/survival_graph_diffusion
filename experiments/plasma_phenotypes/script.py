import sys

sys.path.append("../../")

import os

import numpy as np

import pandas as pd

import torch

import warnings
warnings.filterwarnings("ignore")

import autocurve.survival.ode as ode

import autocurve.multiomics as multiomics

import argparse

parser=argparse.ArgumentParser(prog='PlasmaPhenotypes', description='This script decodes ADNI participants with plasma but no tau PET landmark into twin read-outs (landmark log-hazard and simulated 2-year tau, amyloid and volume change) with the plasma template decoder, recalibrated per frozen rate-map fit on the twin participants with landmark plasma, averaged over the fits. Participants are kept at global CDR 0 or 0.5 at the CDR visit nearest the first draw (within 183 days)', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='regional_adni.pt', action='store')
parser.add_argument('-cv', '--cv', type=str, required=True, help='twin_cv output with the rm_pet fits', action='store')
parser.add_argument('-p', '--plasma_csv', type=str, required=True, action='store')
parser.add_argument('-U', '--ucb_tau', type=str, required=True, action='store')
parser.add_argument('-C', '--cdr_csv', type=str, required=True, help='ADNI CDR table (RID, VISDATE, CDGLOBAL)', action='store')
parser.add_argument('-D', '--demog_csv', type=str, required=True, help='ADNI PTDEMOG (RID, PTGENDER, PTDOB)', action='store')
parser.add_argument('-H', '--horizon', type=float, default=2.0, action='store')
parser.add_argument('-e', '--epochs', type=int, default=2000, action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 16)))
step=ode.CFG["step"]
DA=torch.load(options.cohort, weights_only=False)
PA=DA["patients"]
R=len(PA[0]["tau0"])
rids=np.array([int(p["RID"]) for p in PA])
V=multiomics.load_plasma(options.plasma_csv, options.ucb_tau, set(rids.tolist()))

#participants outside the twin cohort, first draw, CDR 0 or 0.5 at the nearest CDR visit within 183 days
T=pd.read_csv(options.plasma_csv, low_memory=False)
T["date"]=pd.to_datetime(T.EXAMDATE, errors="coerce")
for a in multiomics.ANALYTES:
	T[a]=pd.to_numeric(T[a], errors="coerce")
T=T.dropna(subset=["date", "pT217_F"])
T=T[~T.RID.isin(set(rids.tolist()))]
T=T.sort_values("date").drop_duplicates("RID")
cdr=pd.read_csv(options.cdr_csv, low_memory=False, usecols=["RID", "VISDATE", "CDGLOBAL"])
cdr["d"]=pd.to_datetime(cdr.VISDATE, errors="coerce")
cdr["g"]=pd.to_numeric(cdr.CDGLOBAL, errors="coerce")
cdr=cdr.dropna(subset=["d", "g"])
cdr=cdr[cdr.g>=0]
m=T[["RID", "date"]].merge(cdr[["RID", "d", "g"]], on="RID")
m["gap"]=(m.d - m.date).dt.days.abs()
m=m.sort_values("gap").drop_duplicates("RID")
ok=set(m.RID[(m.gap<=183) & (m.g<=0.5)])
print(f"plasma-only with a first draw: {len(T)}; CDR 0/0.5 within 183 d of the draw (kept): {len(ok)}")
new=T[T.RID.isin(ok)][["RID", "date"] + multiomics.ANALYTES].reset_index(drop=True)
nn=len(new)

def logstd(X, means, sds):
	Z=X.copy().astype(float)
	for k in range(4):
		if(multiomics.LOGS[k]):
			Z[:, k]=np.log(np.where(Z[:, k]>0, Z[:, k], np.nan))
	Z=(Z - means) / sds
	return np.nan_to_num(Z), ~np.isnan(Z)

g=np.unique(np.round(np.array([0.0, options.horizon]) / step) * step)
k0, k2=0, len(g) - 1
acc={k: np.zeros(nn) for k in ["logh0", "dtau", "dvol", "damy"]}
cnt=0
for seed in range(1, 6):
	for fold in range(5):
		mf=os.path.join(options.cv, f"s{seed}_f{fold}", "rm_pet_model.pt")
		if(not os.path.exists(mf)):
			print("MISSING", mf)
			continue
		mdl, ck=ode.load_model(mf, DA["W"], DA["nodes"])
		Pn=ode.transform(PA, *ck["ref"])
		Z, means, sds=multiomics.stand(V, [int(r) for r in rids])#calibration: twin participants with landmark plasma
		keep, X=[], []
		for i in range(len(PA)):
			rid=int(rids[i])
			if(rid not in Z):
				continue
			t, z, mk=Z[rid]
			pre=t<=0.25
			if(not pre.any()):
				continue
			j=np.argmax(t[pre])
			keep.append(i)
			X.append(z[pre][j] * mk[pre][j])
		c0c=torch.tensor(np.stack([Pn[i]["tau0"] for i in keep]), dtype=torch.float32)
		a0c=torch.tensor(np.stack([Pn[i]["amy0"] for i in keep]), dtype=torch.float32)
		dec, _=multiomics.fit_template(torch.tensor(np.stack(X), dtype=torch.float32), c0c, a0c, options.epochs)
		Zn, mkn=logstd(new[multiomics.ANALYTES].values, means, sds)
		with torch.no_grad():
			cn, an=dec(torch.tensor(Zn * mkn, dtype=torch.float32))
			Pdec=[{"tau0": cn[i].numpy(), "amy0": an[i].numpy()} for i in range(nn)]
			h=(mdl.head.bias + mdl.hazard_state(torch.stack([cn, an, torch.zeros_like(cn)], 1))).numpy().ravel()
			Y=ode.simulate(mdl, Pdec, list(range(nn)), np.zeros((nn, 0), np.float32), g).detach().numpy()
		acc["logh0"]+=h
		acc["dtau"]+=(Y[k2, :, :R] - Y[k0, :, :R]).mean(1)
		acc["damy"]+=(Y[k2, :, R:2 * R] - Y[k0, :, R:2 * R]).mean(1)
		acc["dvol"]+=(Y[k2, :, 2 * R:3 * R] - Y[k0, :, 2 * R:3 * R]).mean(1)
		cnt+=1
		print(f"s{seed}_f{fold} done (calibration n={len(keep)})", flush=True)
dg=pd.read_csv(options.demog_csv, low_memory=False, usecols=["RID", "PTGENDER", "PTDOB"]).drop_duplicates("RID")
dg["dob"]=pd.to_datetime(dg.PTDOB, format="%m/%Y", errors="coerce")
df=new[["RID", "date"]].merge(dg, on="RID", how="left")
df["age"]=(df.date - df.dob).dt.days / 365.25
df["female"]=(pd.to_numeric(df.PTGENDER, errors="coerce")==2).astype(float)
for k, c in [("logh0_pl", "logh0"), ("sim_dtau2y_pl", "dtau"), ("sim_dvol2y_pl", "dvol"), ("sim_damy2y_pl", "damy")]:
	df[k]=acc[c] / max(cnt, 1)
df[["RID", "logh0_pl", "sim_dtau2y_pl", "sim_dvol2y_pl", "sim_damy2y_pl", "age", "female"]].to_csv(os.path.join(options.save_path, "plasma_pheno_rid.tsv"), sep="\t", index=False)
print("fits averaged:", cnt)
