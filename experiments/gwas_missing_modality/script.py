import sys

sys.path.append("../../")

import os

import argparse

import numpy as np

import pandas as pd

from autocurve.genetics.phenotypes import panel_samples, read_eigenvec, pc_columns, core_samples, trim_pcs, add_array_dummies, add_dummies, rank_int_within, nonconstant, full_rank, write_plink, masked

parser=argparse.ArgumentParser(prog='GWASMissingModality', description='Builds the plink2 files of the pooled missing-modality GWAS: twin phenotypes (tier T0, out of fold) pooled with the decoded tiers, rank-inverse-normal within tier, tier dummies, covariates age, sex, PCs and array; plus keep/covariate files of the participants new to this run and of each tier.', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-p', '--panel', type=str, required=True, action='store', help='panel folder (all.psam, king.king.cutoff.in.id, pca.eigenvec, array_batch.tsv)')
parser.add_argument('-t', '--twin_pheno', type=str, required=True, action='store', help='twin_pheno_rid.tsv')
parser.add_argument('-m', '--mm_pheno', type=str, required=True, action='store', help='mm_pheno_rid.tsv (columns RID, tier, G1, G2, age, female, logh0, damy, dtau, dvol)')
parser.add_argument('-f', '--features', type=str, required=True, action='store', help='landmark feature table with RID, age, female')
parser.add_argument('-r', '--previous', type=str, required=True, action='store', help='pheno.plink of the combined PET + plasma run; its participants are not "fresh"')
parser.add_argument('-o', '--out', type=str, required=True, action='store')
parser.add_argument('-k', '--keep', type=str, default=None, action='store', help='optional keep list (e.g. European subset)')
parser.add_argument('-e', '--eigenvec', type=str, default=None, action='store', help='optional eigenvec replacing the panel PCs')
parser.add_argument('-n', '--n_pcs', type=int, default=10, action='store', help='number of PCs as covariates')
parser.add_argument('-c', '--core_sd', type=float, default=None, action='store', help='keep only samples within this many SD of the eigenvec sample on PC1-6')
parser.add_argument('-a', '--measured_tiers', type=str, nargs='*', default=None, action='store', help='tiers with measured amyloid; writes keep_measamy.txt and covar_measamy.plink')
parser.add_argument('-M', '--min_tier', type=int, default=50, action='store', help='minimum size of a tier to write its own arm')

options=parser.parse_args()

panel=options.panel
twin_pheno=options.twin_pheno
mm_pheno=options.mm_pheno
features=options.features
previous=options.previous
out=options.out
keep=options.keep
eigenvec=options.eigenvec or os.path.join(panel, "pca.eigenvec")
n_pcs=options.n_pcs
core_sd=options.core_sd
measured_tiers=options.measured_tiers
min_tier=options.min_tier

P=["logh0", "damy", "dtau", "dvol"]

os.makedirs(out, exist_ok=True)

samples=panel_samples(panel, keep)

pet=pd.read_csv(twin_pheno, sep="\t").dropna(subset=["logh0_oof"]).merge(pd.read_csv(features)[["RID", "age", "female"]], on="RID")
pet=pet.rename(columns={"logh0_oof": "logh0", "sim_dtau2y": "dtau", "sim_dvol2y": "dvol", "sim_damy2y": "damy"})
pet["tier"]="T0"
mm=pd.read_csv(mm_pheno, sep="\t")
mm=mm[mm.G1.astype(bool) & ~mm.RID.isin(set(pet.RID))].dropna(subset=["logh0", "damy", "age", "female"]).copy()#patterns failing G1 dropped
mm.loc[~mm.G2.astype(bool), ["dtau", "dvol"]]=np.nan#tau and volume rates missing where G2 fails

df=pd.concat([pet[["RID", "age", "female", "tier"] + P], mm[["RID", "age", "female", "tier"] + P]]).dropna(subset=["age", "female"])
df=df.merge(samples, on="RID").drop_duplicates("RID")

ev=read_eigenvec(eigenvec)
pcs=pc_columns(ev, n_pcs)
if(core_sd is not None):
	df=df[df.IID.isin(core_samples(ev, core_sd))]
df=df.merge(ev[["IID"] + pcs], on="IID")
df=trim_pcs(df, pcs[:4], sequential=True)

df, arr_cols=add_array_dummies(df, os.path.join(panel, "array_batch.tsv"), dtype=float)
df, tier_cols=add_dummies(df, "tier", "tier", "T0")

for p in P:
	df[p + "_int"]=rank_int_within(df, p, "tier")

df["fresh"]=~df.IID.isin(set(pd.read_csv(previous, sep="\t").iloc[:, 1].astype(str)))
print("pooled n =", masked(len(df)), "| per tier:", {k: masked(v) for k, v in df.tier.value_counts().sort_index().items()},
	"| fresh:", masked(int(df.fresh.sum())), "| with tau/volume rate:", masked(int(df.dtau_int.notna().sum())))

base=["age", "female"] + pcs
write_plink(df, [p + "_int" for p in P], os.path.join(out, "pheno.plink"), na_rep="NA")
write_plink(df, base + arr_cols + tier_cols, os.path.join(out, "covar.plink"))

def write_arm(tag, s, rank=True):
	cc=nonconstant(s, base + arr_cols + tier_cols)
	if(rank):
		cc=full_rank(s, cc)#tier dummies are redundant inside a tier
	write_plink(s, [], os.path.join(out, f"keep_{tag}.txt"))
	write_plink(s, cc, os.path.join(out, f"covar_{tag}.plink"))

write_arm("fresh", df[df.fresh])
for t in sorted(df.tier.unique()):
	if(t!="T0" and (df.tier==t).sum()>=min_tier):
		write_arm(t, df[df.tier==t])
if(measured_tiers):
	s=df[df.tier.isin(measured_tiers)]
	write_arm("measamy", s, rank=False)
	print("measured-amyloid sample n =", masked(len(s)))
df[["IID", "RID", "tier", "fresh"]].to_csv(os.path.join(out, "sample.tsv"), sep="\t", index=False)
