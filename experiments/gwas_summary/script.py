import sys

sys.path.append("../../")

import argparse

import matplotlib

matplotlib.use("Agg")

from autocurve.genetics.plots import summarise_gwas

parser=argparse.ArgumentParser(prog='GWASSummary', description='Genomic-control lambda, Manhattan and QQ plots and top hits (p<1e-5) of every plink2 gwas.<phenotype>.glm.linear in a folder.', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-d', '--dir', type=str, required=True, action='store', help='folder with the plink2 --glm outputs')
parser.add_argument('-o', '--out', type=str, default=None, action='store', help='output folder (default: --dir)')

options=parser.parse_args()

glm_dir=options.dir
out=options.out

summary=summarise_gwas(glm_dir, out)
print(summary.to_string(index=False))
