import sys

sys.path.append("../../")

import os

import argparse

import numpy as np

import pandas as pd

from autocurve.genetics import mr as M

from autocurve.genetics.exposures import FULL, FULL_FAMILY, SCREEN

parser=argparse.ArgumentParser(prog='MRScreen', description='MR screen of public traits against the twin phenotypes (missing-modality European GWAS): AD liability as positive control, height, hair colour and tanning as calibration traits, Benjamini-Hochberg over the screened traits x 2 primary outcomes, measured-amyloid participants as sensitivity outcome.', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-p', '--panel', type=str, required=True, action='store', help='panel folder (all.pgen/pvar/psam)')
parser.add_argument('-k', '--keep', type=str, required=True, action='store', help='European keep list (LD reference for clumping)')
parser.add_argument('-s', '--sumstats', type=str, required=True, action='store', help='folder with the complete exposure files')
parser.add_argument('-S', '--sumstats_sig', type=str, required=True, action='store', help='folder with the pre-filtered (p<1e-5) exposure files')
parser.add_argument('-g', '--pgs', type=str, required=True, action='store', help='PGS Catalog hmPOS file with the AD lead variants (PGS002280)')
parser.add_argument('-m', '--mm', type=str, required=True, action='store', help='European missing-modality GWAS folder (with measamy/)')
parser.add_argument('-e', '--pet', type=str, required=True, action='store', help='European PET-arm GWAS folder')
parser.add_argument('-o', '--out', type=str, required=True, action='store')
parser.add_argument('-P', '--plink2', type=str, default="plink2", action='store')
parser.add_argument('-r', '--seed', type=int, default=0, action='store', help='seed of the weighted-median bootstrap')

options=parser.parse_args()

panel=options.panel
keep=options.keep
sumstats=options.sumstats
sumstats_sig=options.sumstats_sig
pgs=options.pgs
mm=options.mm
pet=options.pet
out=options.out
plink2=options.plink2
rng=np.random.default_rng(options.seed)

OUTCOMES={#label: (file, role)
	"twin_hazard": (os.path.join(mm, "gwas.logh0_int.glm.linear"), "primary"),
	"sim_amyloid_rate": (os.path.join(mm, "gwas.damy_int.glm.linear"), "primary"),
	"twin_hazard_measured_amyloid": (os.path.join(mm, "measamy", "gwas.logh0_int.glm.linear"), "sensitivity"),
	"sim_amyloid_rate_measured_amyloid": (os.path.join(mm, "measamy", "gwas.damy_int.glm.linear"), "sensitivity"),
	"sim_tau_rate": (os.path.join(mm, "gwas.dtau_int.glm.linear"), "secondary"),
	"sim_volume_rate": (os.path.join(mm, "gwas.dvol_int.glm.linear"), "secondary"),
	"centiloid_PET": (os.path.join(pet, "gwas.centiloid_int.glm.linear"), "secondary"),
	"meta_temporal_tau_PET": (os.path.join(pet, "gwas.mt_tau0_int.glm.linear"), "secondary"),
}
COLS=["ivw_beta", "ivw_se", "ivw_p", "Q_p", "wmedian_beta", "wmedian_se", "wmedian_p", "egger_beta", "egger_p", "egger_int_p"]

for lab, (f, _) in OUTCOMES.items():
	if(not os.path.exists(f)):
		sys.exit("MISSING outcome " + f)
os.makedirs(os.path.join(out, "clump"), exist_ok=True)

pv=M.read_pvar(os.path.join(panel, "all.pvar"))
fam={"AD_liability": "positive control", **FULL_FAMILY, **{k: v[0] for k, v in SCREEN.items()}}
inst={}
for name in fam:
	if(name=="AD_liability"):
		raw=M.read_pgs_lead_variants(pgs)
	elif(name in FULL):
		f, sep, cm, per_sd=FULL[name]
		raw=M.read_exposure(os.path.join(sumstats, f), cm, sep=sep, per_sd=per_sd, chunksize=1_000_000)
	else:
		_, f, sep, cm, per_sd, n=SCREEN[name]
		raw=M.read_exposure(os.path.join(sumstats_sig, f + ".txt.gz"), cm, sep=sep, per_sd=per_sd, n=n, strict=True)
	m=M.harmonise(raw, pv)
	if(name=="AD_liability"):
		sel, how=m, "published_lead_variants"
	elif(len(m)==0):
		sel, how=m, "none"
	else:
		sel, how=M.clump(m, os.path.join(out, "clump", name), plink2, os.path.join(panel, "all"), keep)
	F=M.mean_f(sel)
	inst[name]=(sel, how, F)
	sel.to_csv(os.path.join(out, f"instruments_{name}.csv"), index=False)
	print(f"{name}: genome-wide significant rows {len(raw)}, in panel {len(m)}, instruments {len(sel)} ({how}), mean F {F:.1f}", flush=True)

ids=set().union(*[set(v[0].ID) for v in inst.values()])
rows=[]
for olab, (f, role) in OUTCOMES.items():
	o=M.read_outcome(f, ids)
	n_out=int(o.OBS_CT.max())
	for name, (sel, how, F) in inst.items():
		e=M.estimate(sel, o, rng, min_snps=3 if name=="AD_liability" else 10)
		r=dict(exposure=name, family=fam[name], outcome=olab, role=role, n_out=n_out, n_snps=e["n_snps"], mean_F=F)
		if("ivw_beta" in e):
			r.update({k: e[k] for k in COLS})
		rows.append(r)
res=pd.DataFrame(rows)
res.to_csv(os.path.join(out, "mr_screen_results.csv"), index=False)

#screen table: primary outcomes, screened traits only
scr=[k for k, v in fam.items() if v not in ("positive control", "calibration")]
P=res[(res.role=="primary")].copy()
T=P[P.exposure.isin(scr)].copy()
m_fam=len(scr) * 2
T["q_fdr"]=np.nan
ok=T.ivw_p.notna()
T.loc[ok, "q_fdr"]=M.benjamini_hochberg(T.loc[ok, "ivw_p"].values, m_fam)
sens=res[res.role=="sensitivity"].assign(outcome=lambda x: x.outcome.str.replace("_measured_amyloid", "")).set_index(["exposure", "outcome"]).ivw_beta
T["sens_beta"]=[sens.get((e, o), np.nan) for e, o in zip(T.exposure, T.outcome)]
cond=(np.sign(T.wmedian_beta)==np.sign(T.ivw_beta)) & (T.wmedian_p<0.05) & (T.egger_int_p>0.05) & (np.sign(T.sens_beta)==np.sign(T.ivw_beta))
T["call"]=np.where(T.ivw_p.isna(), "not testable", np.where((T.q_fdr<0.05) & cond, "supported", np.where(T.q_fdr<0.05, "suggestive", "")))
pc=P[P.exposure=="AD_liability"]
cal=P[P.family=="calibration"]
pc_ok=bool(((pc.ivw_beta>0) & (pc.ivw_p<0.001)).all())
cal_ok=bool(not (cal.ivw_p<0.05 / 6).any())
if(not (pc_ok and cal_ok)):
	T["call"]=T.call.replace({"supported": "passes rule, screen not calibrated"})
T.to_csv(os.path.join(out, "mr_screen_primary.csv"), index=False)

pd.set_option("display.width", 260)
pd.set_option("display.max_rows", 400)
show=["exposure", "outcome", "n_snps", "ivw_beta", "ivw_se", "ivw_p", "wmedian_beta", "wmedian_p", "egger_int_p", "Q_p"]
print(f"\nfamily size for FDR: {m_fam}; positive control ok: {pc_ok}; calibration ok: {cal_ok}")
print("\nPOSITIVE CONTROL and CALIBRATION (primary outcomes)")
print(pd.concat([pc, cal])[show].round(4).to_string(index=False))
print("\nSCREEN, primary outcomes, sorted by p")
print(T.sort_values("ivw_p")[show + ["q_fdr", "sens_beta", "call"]].round(4).to_string(index=False))
print("\nSECONDARY (descriptive), p < 0.01 only")
print(res[(res.role=="secondary") & (res.ivw_p<0.01)][show].round(4).to_string(index=False))
