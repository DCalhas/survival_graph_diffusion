import sys

sys.path.append("../../")

import os

import argparse

import pandas as pd

from autocurve.genetics.phenotypes import panel_samples, read_eigenvec, pc_columns, trim_pcs, add_array_dummies, rank_int, write_plink, masked

parser=argparse.ArgumentParser(prog='GWASTwin', description='Builds the plink2 phenotype and covariate files of the GWAS of the digital-twin phenotypes (PET arm): unrelated panel samples with an out-of-fold twin hazard, 6-SD PC trim, rank-inverse-normal phenotypes, covariates age, sex, PC1-10 and array.', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-p', '--panel', type=str, required=True, action='store', help='panel folder (all.psam, king.king.cutoff.in.id, pca.eigenvec, array_batch.tsv)')
parser.add_argument('-t', '--twin_pheno', type=str, required=True, action='store', help='twin_pheno_rid.tsv')
parser.add_argument('-f', '--features', type=str, required=True, action='store', help='landmark feature table with RID, age, female')
parser.add_argument('-o', '--out', type=str, required=True, action='store')
parser.add_argument('-k', '--keep', type=str, default=None, action='store', help='optional keep list (e.g. European subset)')
parser.add_argument('-e', '--eigenvec', type=str, default=None, action='store', help='optional eigenvec replacing the panel PCs')

options=parser.parse_args()

panel=options.panel
twin_pheno=options.twin_pheno
features=options.features
out=options.out
keep=options.keep
eigenvec=options.eigenvec or os.path.join(panel, "pca.eigenvec")

PHENOS=["logh0_oof", "sim_dtau2y", "sim_dvol2y", "sim_damy2y", "hz_tau0", "hz_amy0", "hz_tau2y", "hz_amy2y", "hz_vol2y", "cl_tau2y", "cl_amy2y", "cl_vol2y", "mt_tau0", "centiloid"]

os.makedirs(out, exist_ok=True)

df=panel_samples(panel, keep)
df=df.merge(pd.read_csv(twin_pheno, sep="\t"), on="RID").dropna(subset=["logh0_oof"])
df=df.merge(pd.read_csv(features)[["RID", "age", "female"]], on="RID").dropna(subset=["age", "female"])

ev=read_eigenvec(eigenvec)
pcs=pc_columns(ev, 10)
df=df.merge(ev[["IID"] + pcs], on="IID")
df=trim_pcs(df, pcs[:4])

df, arr_cols=add_array_dummies(df, os.path.join(panel, "array_batch.tsv"), dtype=int)

for p in PHENOS:
	df[p + "_int"]=rank_int(df[p])

print("analysis sample n =", masked(len(df)))
write_plink(df, [p + "_int" for p in PHENOS], os.path.join(out, "pheno.plink"))
write_plink(df, ["age", "female"] + pcs + arr_cols, os.path.join(out, "covar.plink"))
