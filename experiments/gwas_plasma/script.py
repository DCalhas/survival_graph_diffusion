import sys

sys.path.append("../../")

import os

import argparse

import pandas as pd

from autocurve.genetics.phenotypes import panel_samples, read_eigenvec, pc_columns, trim_pcs, add_array_dummies, rank_int_within, nonconstant, write_plink, masked

parser=argparse.ArgumentParser(prog='GWASPlasma', description='Builds the plink2 files of the combined GWAS of the twin phenotypes measured from PET and decoded from plasma: rank-inverse-normal within source, source covariate; also the keep and covariate files of the plasma-decoded arm alone.', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-p', '--panel', type=str, required=True, action='store', help='panel folder (all.psam, king.king.cutoff.in.id, pca.eigenvec, array_batch.tsv)')
parser.add_argument('-t', '--twin_pheno', type=str, required=True, action='store', help='twin_pheno_rid.tsv')
parser.add_argument('-P', '--plasma_pheno', type=str, required=True, action='store', help='plasma_pheno_rid.tsv')
parser.add_argument('-f', '--features', type=str, required=True, action='store', help='landmark feature table with RID, age, female')
parser.add_argument('-o', '--out', type=str, required=True, action='store')
parser.add_argument('-k', '--keep', type=str, default=None, action='store', help='optional keep list (e.g. European subset)')
parser.add_argument('-e', '--eigenvec', type=str, default=None, action='store', help='optional eigenvec replacing the panel PCs')

options=parser.parse_args()

panel=options.panel
twin_pheno=options.twin_pheno
plasma_pheno=options.plasma_pheno
features=options.features
out=options.out
keep=options.keep
eigenvec=options.eigenvec or os.path.join(panel, "pca.eigenvec")

P=["logh0", "dtau", "dvol", "damy"]

os.makedirs(out, exist_ok=True)

samples=panel_samples(panel, keep)

pet=pd.read_csv(twin_pheno, sep="\t").dropna(subset=["logh0_oof"])
pet=pet.merge(pd.read_csv(features)[["RID", "age", "female"]], on="RID")
pet=pet.rename(columns={"logh0_oof": "logh0", "sim_dtau2y": "dtau", "sim_dvol2y": "dvol", "sim_damy2y": "damy"})
pl=pd.read_csv(plasma_pheno, sep="\t").dropna(subset=["logh0_pl", "age"])
pl=pl.rename(columns={"logh0_pl": "logh0", "sim_dtau2y_pl": "dtau", "sim_dvol2y_pl": "dvol", "sim_damy2y_pl": "damy"})
pl=pl[~pl.RID.isin(set(pet.RID))]
pet["src"]=0
pl["src"]=1

df=pd.concat([pet[["RID", "age", "female", "src"] + P], pl[["RID", "age", "female", "src"] + P]])
df=df.merge(samples, on="RID").drop_duplicates("RID")

ev=read_eigenvec(eigenvec)
pcs=pc_columns(ev, 10)
df=df.merge(ev[["IID"] + pcs], on="IID")
df=trim_pcs(df, pcs[:4], sequential=True)

df, arr_cols=add_array_dummies(df, os.path.join(panel, "array_batch.tsv"), dtype=float)

for p in P:
	df[p + "_int"]=rank_int_within(df, p, "src")

n=len(df)
npl=int((df.src==1).sum())
print("combined n =", masked(n), "(pet", masked(n - npl), ", plasma", masked(npl), ")")
write_plink(df, [p + "_int" for p in P], os.path.join(out, "pheno.plink"))
write_plink(df, ["age", "female", "src"] + pcs + arr_cols, os.path.join(out, "covar.plink"))

#plasma-decoded arm alone: same phenotypes, covariates without src and without constant columns
sub=df[df.src==1]
write_plink(sub, [], os.path.join(out, "keep_plasma.txt"))
write_plink(sub, nonconstant(sub, ["age", "female"] + pcs + arr_cols), os.path.join(out, "covar_plasma.plink"))
