import sys

sys.path.append("../../")

import os

import argparse

import pandas as pd

from autocurve.genetics.phenotypes import european_ancestry, write_plink, masked

parser=argparse.ArgumentParser(prog='EuropeanAncestry', description='Genetic European subset of the panel: samples within 6 SD on PC1-4 of the self-reported White, non-Hispanic cloud (one 4-SD trimming pass). Samples without an RID are classified genetically like the others.', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-p', '--panel', type=str, required=True, action='store', help='panel folder with pca.eigenvec')
parser.add_argument('-d', '--demog', type=str, required=True, action='store', help='ADNI PTDEMOG table (RID, VISDATE, PTRACCAT, PTETHCAT)')
parser.add_argument('-o', '--out', type=str, required=True, action='store', help='writes eur.keep')

options=parser.parse_args()

panel=options.panel
demog=options.demog
out=options.out

os.makedirs(out, exist_ok=True)

d, ref=european_ancestry(os.path.join(panel, "pca.eigenvec"), demog)
write_plink(d[d.eur], [], os.path.join(out, "eur.keep"))

print("panel samples:", masked(len(d)), "; reference cloud:", masked(len(ref)), "; genetic EUR:", masked(int(d.eur.sum())))
rc=d.PTRACCAT.astype(str).where(d.PTRACCAT.notna(), "no RID / missing")
tab=pd.crosstab(rc, d.eur)
print("self-report (PTRACCAT) x genetic EUR, masked:")
for r, row in tab.iterrows():
	print(f"  {r}: EUR {masked(row.get(True, 0))}, not EUR {masked(row.get(False, 0))}")
