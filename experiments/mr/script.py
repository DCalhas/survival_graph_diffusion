import sys

sys.path.append("../../")

import os

import argparse

import numpy as np

import pandas as pd

from autocurve.genetics import mr as M

from autocurve.genetics.exposures import FULL

parser=argparse.ArgumentParser(prog='MR', description='Two-sample MR of six public exposures (AD liability from published lead variants, LDL, BMI, systolic BP, type 2 diabetes, education) onto the twin phenotypes; outcome GWAS in genetic Europeans, effects oriented to the panel ALT allele. IVW (multiplicative random effects), weighted median, MR-Egger, Cochran Q.', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-p', '--panel', type=str, required=True, action='store', help='panel folder (all.pgen/pvar/psam)')
parser.add_argument('-k', '--keep', type=str, required=True, action='store', help='European keep list (LD reference for clumping)')
parser.add_argument('-s', '--sumstats', type=str, required=True, action='store', help='folder with the complete exposure files')
parser.add_argument('-g', '--pgs', type=str, required=True, action='store', help='PGS Catalog hmPOS file with the AD lead variants (PGS002280)')
parser.add_argument('-c', '--combined', type=str, required=True, action='store', help='European combined PET + plasma GWAS folder (primary outcomes)')
parser.add_argument('-e', '--pet', type=str, required=True, action='store', help='European PET-arm GWAS folder (secondary outcomes)')
parser.add_argument('-o', '--out', type=str, required=True, action='store')
parser.add_argument('-P', '--plink2', type=str, default="plink2", action='store')
parser.add_argument('-r', '--seed', type=int, default=0, action='store', help='seed of the weighted-median bootstrap')

options=parser.parse_args()

panel=options.panel
keep=options.keep
sumstats=options.sumstats
pgs=options.pgs
combined=options.combined
pet=options.pet
out=options.out
plink2=options.plink2
rng=np.random.default_rng(options.seed)

OUTCOMES={#label: (file, primary)
	"twin_hazard": (os.path.join(combined, "gwas.logh0_int.glm.linear"), True),
	"sim_amyloid_rate": (os.path.join(combined, "gwas.damy_int.glm.linear"), True),
	"sim_tau_rate_PET": (os.path.join(pet, "gwas.sim_dtau2y_int.glm.linear"), False),
	"sim_volume_rate_PET": (os.path.join(pet, "gwas.sim_dvol2y_int.glm.linear"), False),
	"centiloid_PET": (os.path.join(pet, "gwas.centiloid_int.glm.linear"), False),
	"meta_temporal_tau_PET": (os.path.join(pet, "gwas.mt_tau0_int.glm.linear"), False),
}
COLS=["mean_F", "clump", "ivw_beta", "ivw_se", "ivw_p", "Q", "Q_p", "wmedian_beta", "wmedian_se", "wmedian_p", "egger_beta", "egger_se", "egger_p", "egger_intercept", "egger_int_p"]

for lab, (f, _) in OUTCOMES.items():
	if(not os.path.exists(f)):
		sys.exit("MISSING outcome " + f)
os.makedirs(os.path.join(out, "clump"), exist_ok=True)

pv=M.read_pvar(os.path.join(panel, "all.pvar"))
inst={}
for name in ["AD_liability"] + list(FULL):
	if(name=="AD_liability"):
		raw=M.read_pgs_lead_variants(pgs)
	else:
		f, sep, cm, per_sd=FULL[name]
		raw=M.read_exposure(os.path.join(sumstats, f), cm, sep=sep, per_sd=per_sd, chunksize=1_000_000)
	m=M.harmonise(raw, pv)
	if(name=="AD_liability"):
		sel, how=m, "published_lead_variants"
	else:
		sel, how=M.clump(m, os.path.join(out, "clump", name), plink2, os.path.join(panel, "all"), keep)
	F=M.mean_f(sel)
	inst[name]=(sel, how, F)
	sel.to_csv(os.path.join(out, f"instruments_{name}.csv"), index=False)
	print(f"{name}: genome-wide significant rows {len(raw)}, in panel after harmonisation {len(m)}, instruments {len(sel)} ({how}), mean F {F:.1f}", flush=True)

ids=set().union(*[set(v[0].ID) for v in inst.values()])
rows=[]
for olab, (f, prim) in OUTCOMES.items():
	o=M.read_outcome(f, ids)
	n_out=int(o.OBS_CT.max())
	for name, (sel, how, F) in inst.items():
		r=dict(mean_F=F, clump=how, **M.estimate(sel, o, rng, min_snps=3))
		row=dict(exposure=name, outcome=olab, primary=prim, n_out=n_out, n_snps=r["n_snps"])
		if(r["n_snps"]>=3):
			row.update({k: r[k] for k in COLS})
		rows.append(row)
res=pd.DataFrame(rows)
res.to_csv(os.path.join(out, "mr_results.csv"), index=False)

pd.set_option("display.width", 250)
show=["exposure", "outcome", "n_snps", "ivw_beta", "ivw_se", "ivw_p", "wmedian_beta", "wmedian_p", "egger_beta", "egger_p", "egger_int_p", "Q_p"]
print("\nPRIMARY (Bonferroni over 6 exposures x 2 outcomes)")
print(res[res.primary][show].round(4).to_string(index=False))
print("\nSECONDARY (descriptive)")
print(res[~res.primary][show].round(4).to_string(index=False))
