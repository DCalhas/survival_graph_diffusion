import sys

sys.path.append("../../")

import os

import argparse

import numpy as np

import pandas as pd

import statsmodels.api as sm

from autocurve.genetics import mr as M

from autocurve.genetics.exposures import FULL_FAMILY, SCREEN

parser=argparse.ArgumentParser(prog='MRScreenCalibration', description='Chooses the ancestry-control setting of the outcome GWAS (number of within-European PCs, core subset) on the calibration traits and the positive control only, then re-estimates the screen at the first qualifying setting. Instruments are those of the screen.', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-i', '--instruments', type=str, required=True, action='store', help='screen output folder with instruments_*.csv')
parser.add_argument('-b', '--base', type=str, required=True, action='store', help='folder with one sub-folder per setting (GLM at the instrument variants, measamy/ inside); outputs go here')
parser.add_argument('-O', '--order', type=str, nargs='+', default=["K10", "K20", "K30", "CORE20"], action='store', help='settings in order of preference')
parser.add_argument('-F', '--ftest', type=str, default="K30", action='store', help='setting with 30 PCs used for the F-test of PCs 11-30')
parser.add_argument('-r', '--seed', type=int, default=0, action='store', help='seed of the weighted-median bootstrap')

options=parser.parse_args()

instruments=options.instruments
base=options.base
order=options.order
ftest=options.ftest
rng=np.random.default_rng(options.seed)

FAM={"AD_liability": "positive control", **FULL_FAMILY, **{k: v[0] for k, v in SCREEN.items()}}
CAL=[k for k, v in FAM.items() if v=="calibration"]
SCR=[k for k, v in FAM.items() if v not in ("positive control", "calibration")]
OUTC={"twin_hazard": ("gwas.logh0_int.glm.linear", "primary"), "sim_amyloid_rate": ("gwas.damy_int.glm.linear", "primary"),
	"twin_hazard_measured_amyloid": ("measamy/gwas.logh0_int.glm.linear", "sensitivity"), "sim_amyloid_rate_measured_amyloid": ("measamy/gwas.damy_int.glm.linear", "sensitivity"),
	"sim_tau_rate": ("gwas.dtau_int.glm.linear", "secondary"), "sim_volume_rate": ("gwas.dvol_int.glm.linear", "secondary")}
PIGMENTATION=[(16, 89.0e6, 90.3e6), (15, 27.5e6, 29.0e6), (6, 0.3e6, 0.5e6), (5, 33.9e6, 34.0e6), (11, 88.8e6, 89.1e6), (20, 32.5e6, 33.9e6)]#major pigmentation loci (MC1R, OCA2/HERC2, IRF4, SLC45A2, TYR, ASIP)
FULL_COLS=["wmedian_beta", "wmedian_p", "egger_int_p"]

inst={n: pd.read_csv(os.path.join(instruments, f"instruments_{n}.csv")) for n in FAM}

def outcome(cfg, f):
	return M.read_outcome(os.path.join(base, cfg, f))

def est(sel, o, name, full=True):
	e=M.estimate(sel, o, rng, full=full, min_snps=3 if name=="AD_liability" else 10)
	r=dict(n_snps=e["n_snps"], n_out=int(o.OBS_CT.max()))
	if("ivw_beta" in e):
		r.update(ivw_beta=e["ivw_beta"], ivw_se=e["ivw_se"], ivw_p=e["ivw_p"], Q_p=e["Q_p"])
		if(full):
			r.update({k: e[k] for k in FULL_COLS})
	return r

def table(cfg, names, full=True, roles=("primary", "sensitivity", "secondary")):
	rows=[]
	for olab, (f, role) in OUTC.items():
		if(role not in roles):
			continue
		o=outcome(cfg, f)
		for n in names:
			rows.append(dict(setting=cfg, exposure=n, family=FAM[n], outcome=olab, role=role, **est(inst[n], o, n, full)))
	return pd.DataFrame(rows)

pd.set_option("display.width", 260)
pd.set_option("display.max_rows", 400)
chosen=None
allcal=[]
for cfg in order:
	t=table(cfg, ["AD_liability"] + CAL, full=False, roles=("primary", "sensitivity"))
	allcal.append(t)
	p=t[t.role=="primary"]
	pc=p[p.exposure=="AD_liability"]
	cal=p[p.exposure.isin(CAL)]
	ok=bool((cal.ivw_p>0.05).all() and ((pc.ivw_p<0.001) & (pc.ivw_beta>0)).all())
	print(f"\n== {cfg}: qualifies: {ok}")
	print(t[["exposure", "outcome", "n_snps", "ivw_beta", "ivw_se", "ivw_p"]].round(4).to_string(index=False))
	if(ok and chosen is None):
		chosen=cfg
pd.concat(allcal).to_csv(os.path.join(base, "calibration_by_setting.csv"), index=False)

#descriptive diagnostics
print(f"\n== tanning at {order[0]} without the major pigmentation loci")
s=inst["Tanning"]
drop=np.zeros(len(s), bool)
for c, a, b in PIGMENTATION:
	drop|=((s.chr==c) & s.pos.between(a, b)).values
for olab in ["twin_hazard", "sim_amyloid_rate"]:
	r=est(s[~drop], outcome(order[0], OUTC[olab][0]), "Tanning", full=False)
	print(f"   {olab}: instruments {r['n_snps']}, beta {r.get('ivw_beta', np.nan):.3f}, se {r.get('ivw_se', np.nan):.3f}, p {r.get('ivw_p', np.nan):.4f}")
print(f"\n== F-test of components 11-30 given the 10-component covariates ({ftest} sample)")
ph=pd.read_csv(os.path.join(base, ftest, "pheno.plink"), sep="\t")
cv=pd.read_csv(os.path.join(base, ftest, "covar.plink"), sep="\t").drop(columns=["#FID"])
d=ph.merge(cv, on="IID")
allc=[c for c in cv.columns if c!="IID" and d[c].nunique()>1]
extra=[f"PC{i}" for i in range(11, 31)]
red=[c for c in allc if c not in extra]
for y in ["logh0_int", "damy_int"]:
	x=d.dropna(subset=[y])
	f1=sm.OLS(x[y].astype(float), sm.add_constant(x[allc].astype(float))).fit()
	f0=sm.OLS(x[y].astype(float), sm.add_constant(x[red].astype(float))).fit()
	F, p, _=f1.compare_f_test(f0)
	print(f"   {y}: F {F:.2f}, p {p:.4f}; R2 {f0.rsquared:.4f} -> {f1.rsquared:.4f}")

if(chosen is None):
	print("\nNO SETTING QUALIFIES: the screen is reported as not calibrated.")
	sys.exit(0)
print(f"\nSELECTED SETTING: {chosen}")
res=table(chosen, list(FAM))
res.to_csv(os.path.join(base, "mr_screen_calibrated_results.csv"), index=False)
T=res[(res.role=="primary") & res.exposure.isin(SCR)].copy()
m_fam=len(SCR) * 2
T["q_fdr"]=np.nan
okp=T.ivw_p.notna()
T.loc[okp, "q_fdr"]=M.benjamini_hochberg(T.loc[okp, "ivw_p"].values, m_fam)
sens=res[res.role=="sensitivity"].assign(outcome=lambda x: x.outcome.str.replace("_measured_amyloid", "")).set_index(["exposure", "outcome"]).ivw_beta
T["sens_beta"]=[sens.get((e, o), np.nan) for e, o in zip(T.exposure, T.outcome)]
cond=(np.sign(T.wmedian_beta)==np.sign(T.ivw_beta)) & (T.wmedian_p<0.05) & (T.egger_int_p>0.05) & (np.sign(T.sens_beta)==np.sign(T.ivw_beta))
T["call"]=np.where(T.ivw_p.isna(), "not testable", np.where((T.q_fdr<0.05) & cond, "supported", np.where(T.q_fdr<0.05, "suggestive", "")))
T.to_csv(os.path.join(base, "mr_screen_calibrated_primary.csv"), index=False)
show=["exposure", "outcome", "n_snps", "ivw_beta", "ivw_se", "ivw_p", "wmedian_beta", "wmedian_p", "egger_int_p", "Q_p"]
print(f"family size {m_fam}")
print("\nPOSITIVE CONTROL and CALIBRATION")
print(res[(res.role!="secondary") & res.exposure.isin(["AD_liability"] + CAL)][show].round(4).to_string(index=False))
print("\nSCREEN at the selected setting, primary outcomes, sorted by p")
print(T.sort_values("ivw_p")[show + ["q_fdr", "sens_beta", "call"]].round(4).to_string(index=False))
print("\nSECONDARY (descriptive), p < 0.01 only")
print(res[(res.role=="secondary") & (res.ivw_p<0.01)][show].round(4).to_string(index=False))
