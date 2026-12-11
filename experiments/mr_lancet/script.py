import sys

sys.path.append("../../")

import os

import argparse

import numpy as np

import pandas as pd

from autocurve.genetics import mr as M

from autocurve.genetics.exposures import NULL, LANCET, prefiltered

parser=argparse.ArgumentParser(prog='MRLancet', description='Empirical null of the MR outcome GWAS (17 traits with no expected effect, sum of squared z against chi-square) and MR of 12 modifiable dementia risk factors (Lancet commission) onto the twin hazard, with an allele-frequency check of each exposure.', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-p', '--panel', type=str, required=True, action='store', help='panel folder (all.pgen/pvar/psam)')
parser.add_argument('-k', '--keep', type=str, required=True, action='store', help='European keep list (LD reference for clumping)')
parser.add_argument('-S', '--sumstats_sig', type=str, required=True, action='store', help='folder with the pre-filtered (p<1e-5) exposure files')
parser.add_argument('-x', '--reference', type=str, required=True, action='store', help='harmonised GWAS Catalog file with rsID positions and frequencies (education, Loh 2018)')
parser.add_argument('-i', '--instruments', type=str, required=True, action='store', help='screen output folder; instruments found there are reused')
parser.add_argument('-m', '--mm', type=str, required=True, action='store', help='European missing-modality GWAS folder (with measamy/)')
parser.add_argument('-o', '--out', type=str, required=True, action='store')
parser.add_argument('-P', '--plink2', type=str, default="plink2", action='store')
parser.add_argument('-r', '--seed', type=int, default=0, action='store', help='seed of the weighted-median bootstrap')

options=parser.parse_args()

panel=options.panel
keep=options.keep
sumstats_sig=options.sumstats_sig
reference=options.reference
instruments=options.instruments
mm=options.mm
out=options.out
plink2=options.plink2
rng=np.random.default_rng(options.seed)

NULLS=["Height", "Hair_colour", "Tanning"] + list(NULL)
OUTC={"twin_hazard": (os.path.join(mm, "gwas.logh0_int.glm.linear"), "primary"), "sim_amyloid_rate": (os.path.join(mm, "gwas.damy_int.glm.linear"), "secondary"),
	"twin_hazard_measured_amyloid": (os.path.join(mm, "measamy", "gwas.logh0_int.glm.linear"), "sensitivity"),
	"sim_amyloid_rate_measured_amyloid": (os.path.join(mm, "measamy", "gwas.damy_int.glm.linear"), "sensitivity"),
	"sim_tau_rate": (os.path.join(mm, "gwas.dtau_int.glm.linear"), "descriptive"), "sim_volume_rate": (os.path.join(mm, "gwas.dvol_int.glm.linear"), "descriptive")}
ALPHA=0.05 / len(LANCET)

os.makedirs(os.path.join(out, "clump"), exist_ok=True)
pd.set_option("display.width", 260)
pd.set_option("display.max_rows", 400)

pv=M.read_pvar(os.path.join(panel, "all.pvar"))
names=["AD_liability"] + NULLS + [e for _, e in LANCET]
inst={}
for n in names:
	old=os.path.join(instruments, f"instruments_{n}.csv")
	if(os.path.exists(old)):
		inst[n]=pd.read_csv(old)
		continue
	if(n=="Hearing_loss"):
		raw, c=M.read_exposure_by_rsid(os.path.join(sumstats_sig, "hearing.txt.gz"), reference)
		print(f"Hearing_loss: significant rsIDs {c['significant']}, mapped to a position {c['mapped']}, alleles consistent {c['consistent']}")
	elif(n=="Cataract"):
		raw=M.read_exposure_odds_ratio(os.path.join(sumstats_sig, "cataract.txt.gz"))
	else:
		_, f, sep, cm, per_sd, nn=prefiltered(n)
		raw=M.read_exposure(os.path.join(sumstats_sig, f + ".txt.gz"), cm, sep=sep, per_sd=per_sd, n=nn, strict=True)
	m=M.harmonise(raw, pv)
	sel, how=M.clump(m, os.path.join(out, "clump", n), plink2, os.path.join(panel, "all"), keep) if len(m) else (m, "none")
	sel.to_csv(os.path.join(out, f"instruments_{n}.csv"), index=False)
	inst[n]=sel
	F=float(((sel.beta / sel.se) ** 2).mean()) if len(sel) else np.nan
	print(f"{n}: genome-wide significant rows {len(raw)}, in panel {len(m)}, instruments {len(sel)} ({how}), mean F {F:.1f}", flush=True)

ids=set().union(*[set(v.ID) for v in inst.values()])
outc={olab: M.read_outcome(f, ids, freq=True) for olab, (f, role) in OUTC.items()}

#allele-frequency check: exposure frequency (ALT) against the panel ALT frequency
fc=[]
for n in names:
	k, r=M.frequency_check(inst[n], outc["twin_hazard"])
	src="no frequency in the file" if n=="Cataract" else "UK Biobank frequency matched by allele label" if n=="Hearing_loss" else "exposure file"
	fc.append(dict(exposure=n, n=k, r=r, source=src))
fc=pd.DataFrame(fc)
fc.to_csv(os.path.join(out, "freq_check.csv"), index=False)
fr=dict(zip(fc.exposure, fc.r))
print("\nALLELE-FREQUENCY CHECK (r between exposure and panel frequency; < 0.9 flags a coding error)")
print(fc.round(3).to_string(index=False))

rows=[]
for olab, (f, role) in OUTC.items():
	for n in names:
		e=M.estimate(inst[n], outc[olab], rng, min_snps=3 if n=="AD_liability" else 10)
		r=dict(exposure=n, outcome=olab, role=role, n_out=int(outc[olab].OBS_CT.max()), n_snps=e["n_snps"])
		if("ivw_beta" in e):
			r.update(ivw_beta=e["ivw_beta"], ivw_se=e["ivw_se"], ivw_p=e["ivw_p"], ci_lo=e["ivw_beta"] - 1.96 * e["ivw_se"], ci_hi=e["ivw_beta"] + 1.96 * e["ivw_se"],
					Q_p=e["Q_p"], wmedian_beta=e["wmedian_beta"], wmedian_p=e["wmedian_p"], egger_int_p=e["egger_int_p"])
		rows.append(r)
R=pd.DataFrame(rows)
R.to_csv(os.path.join(out, "all_results.csv"), index=False)

#empirical null
print(f"\nEMPIRICAL NULL ({len(NULLS)} traits)")
cal_ok=True
N=R[R.exposure.isin(NULLS)].copy()
N["z"]=N.ivw_beta / N.ivw_se
for olab in ["twin_hazard", "sim_amyloid_rate"]:
	x=N[N.outcome==olab]
	s, k, crit, p=M.null_calibration(x.z)
	ok=s<crit
	cal_ok&=ok
	print(f"  {olab}: traits {k}, sum z^2 = {s:.2f} (95 % point {crit:.2f}, p = {p:.3f}); p < 0.05 in {int((x.ivw_p<0.05).sum())} of {k}; calibrated: {ok}")
for olab in ["twin_hazard_measured_amyloid", "sim_amyloid_rate_measured_amyloid"]:
	x=N[N.outcome==olab]
	s, k, crit, p=M.null_calibration(x.z)
	print(f"  (descriptive) {olab}: sum z^2 = {s:.2f}, p = {p:.3f}; p < 0.05 in {int((x.ivw_p<0.05).sum())} of {k}")
t=N[N.outcome.isin(["twin_hazard", "sim_amyloid_rate"])].pivot(index="exposure", columns="outcome", values=["ivw_beta", "ivw_p"]).loc[NULLS]
t.insert(0, "n_snps", N[N.outcome=="twin_hazard"].set_index("exposure").n_snps.loc[NULLS])
print(t.round(4).to_string())
N.to_csv(os.path.join(out, "null_calibration.csv"), index=False)

#risk factors
L=[]
for factor, n in LANCET:
	g=R[R.exposure==n].set_index("outcome")
	p=g.loc["twin_hazard"]
	r=dict(factor=factor, exposure=n, n_snps=int(p.n_snps), freq_r=fr.get(n, np.nan))
	if(pd.notna(p.get("ivw_p", np.nan))):
		sb=g.loc["twin_hazard_measured_amyloid"].ivw_beta
		cond=(np.sign(p.wmedian_beta)==np.sign(p.ivw_beta)) and p.wmedian_p<0.05 and p.egger_int_p>0.05 and np.sign(sb)==np.sign(p.ivw_beta) and not (fr.get(n, 1)<0.9)
		call="supported" if (p.ivw_p<ALPHA and cond and cal_ok) else "passes threshold only" if p.ivw_p<ALPHA else ""
		r.update(hazard_beta=p.ivw_beta, hazard_se=p.ivw_se, ci_lo=p.ci_lo, ci_hi=p.ci_hi, hazard_p=p.ivw_p, wmedian_beta=p.wmedian_beta, wmedian_p=p.wmedian_p, egger_int_p=p.egger_int_p,
				sens_beta=sb, amyloid_beta=g.loc["sim_amyloid_rate"].ivw_beta, amyloid_p=g.loc["sim_amyloid_rate"].ivw_p,
				tau_beta=g.loc["sim_tau_rate"].get("ivw_beta", np.nan), tau_p=g.loc["sim_tau_rate"].get("ivw_p", np.nan),
				vol_beta=g.loc["sim_volume_rate"].get("ivw_beta", np.nan), vol_p=g.loc["sim_volume_rate"].get("ivw_p", np.nan), call=call)
	else:
		r.update(call="not testable (fewer than 10 instruments)")
	L.append(r)
L=pd.DataFrame(L)
L.to_csv(os.path.join(out, "lancet_results.csv"), index=False)
print(f"\nLANCET FACTORS -> twin hazard (Bonferroni alpha {ALPHA:.4f}); outcome GWAS calibrated: {cal_ok}")
print(L[["factor", "exposure", "n_snps", "hazard_beta", "hazard_se", "ci_lo", "ci_hi", "hazard_p", "wmedian_beta", "wmedian_p", "egger_int_p", "sens_beta", "freq_r", "call"]].round(4).to_string(index=False))
print("\nchannels (amyloid, tau and volume rates; descriptive)")
print(L[["factor", "amyloid_beta", "amyloid_p", "tau_beta", "tau_p", "vol_beta", "vol_p"]].round(4).to_string(index=False))
a=R[(R.exposure=="AD_liability") & (R.outcome=="twin_hazard")].iloc[0]
print(f"\nreference, AD liability -> twin hazard: {a.ivw_beta:.3f} (se {a.ivw_se:.3f}, p {a.ivw_p:.1e})")
