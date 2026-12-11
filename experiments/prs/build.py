import sys

sys.path.append("../../")

import argparse

from autocurve.genetics.prs import panel_ids, match_pgs, write_score_files

parser=argparse.ArgumentParser(prog='PRSBuild', description='Builds plink2 score files (full and APOE region excluded) from a PGS Catalog hmPOS GRCh37 scoring file matched to the panel variants.', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-v', '--pvar', type=str, required=True, action='store', help='panel all.pvar')
parser.add_argument('-g', '--pgs', type=str, required=True, action='store', help='PGS Catalog hmPOS scoring file (e.g. PGS002280_hmPOS_GRCh37.txt.gz)')
parser.add_argument('-o', '--out', type=str, required=True, action='store', help='writes score_full.txt and score_noapoe.txt')

options=parser.parse_args()

pvar=options.pvar
pgs=options.pgs
out=options.out

rows, indel, miss=match_pgs(pgs, panel_ids(pvar))
n_region=write_score_files(rows, out)
print(f"matched {len(rows)} (indels skipped {indel}, unmatched {miss}); APOE-region excluded from noapoe: {n_region}")
