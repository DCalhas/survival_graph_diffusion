import sys

sys.path.append("../../")

import os

import numpy as np

import nibabel as nib

import argparse

parser=argparse.ArgumentParser(prog='TwinGraph', description='This script builds the two Desikan-68 cortical graphs used by the rate-map ODE: graph_dk68.npz, the fsaverage surface graph (edge weight = number of white-surface mesh edges crossing between two parcels, no interhemispheric edges), and graph_sc68.npz, the HCP group structural connectome of the ENIGMA Toolbox reordered to the same nodes; both are scaled to mean weighted degree 1', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-fs', '--fsaverage', type=str, required=True, help='FreeSurfer subjects/fsaverage directory', action='store')
parser.add_argument('-sc', '--connectome', type=str, required=True, help='directory with strucMatrix_ctx.csv and strucLabels_ctx.csv (ENIGMA Toolbox HCP connectivity)', action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

DK=["bankssts", "caudalanteriorcingulate", "caudalmiddlefrontal", "cuneus", "entorhinal", "fusiform", "inferiorparietal",
	"inferiortemporal", "isthmuscingulate", "lateraloccipital", "lateralorbitofrontal", "lingual", "medialorbitofrontal",
	"middletemporal", "parahippocampal", "paracentral", "parsopercularis", "parsorbitalis", "parstriangularis", "pericalcarine",
	"postcentral", "posteriorcingulate", "precentral", "precuneus", "rostralanteriorcingulate", "rostralmiddlefrontal",
	"superiorfrontal", "superiorparietal", "superiortemporal", "supramarginal", "frontalpole", "temporalpole",
	"transversetemporal", "insula"]
NODES=[f"{h}_{r}" for h in ("lh", "rh") for r in DK]

def hemi(h):
	lab, ctab, names=nib.freesurfer.read_annot(os.path.join(options.fsaverage, "label", f"{h}.aparc.annot"))
	names=[n.decode() for n in names]
	xyz, faces=nib.freesurfer.read_geometry(os.path.join(options.fsaverage, "surf", f"{h}.white"))
	e=np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
	la, lb=lab[e[:, 0]], lab[e[:, 1]]
	k=(la!=lb) & (la>=0) & (lb>=0)
	idx={r: i for i, r in enumerate(DK)}
	W=np.zeros((34, 34))
	C=np.zeros((34, 3))
	for a, b in zip(la[k], lb[k]):
		na, nb=names[a], names[b]
		if(na in idx and nb in idx):
			W[idx[na], idx[nb]]+=1
	for r, i in idx.items():
		C[i]=xyz[lab==names.index(r)].mean(0)
	return (W + W.T) / 2, C

def structural():
	lab=open(os.path.join(options.connectome, "strucLabels_ctx.csv")).read().strip().split(",")
	M=np.loadtxt(os.path.join(options.connectome, "strucMatrix_ctx.csv"), delimiter=",")
	name={l: ("lh_" if l.startswith("L_") else "rh_") + l[2:] for l in lab}
	order=[lab.index(next(l for l in lab if name[l]==n)) for n in NODES]
	W=M[np.ix_(order, order)]
	W=(W + W.T) / 2
	np.fill_diagonal(W, 0)
	return W / W.sum(1).mean()

S=structural()
np.savez(os.path.join(options.save_path, "graph_sc68.npz"), W=S, nodes=np.array(NODES))
print("SC: density %.2f, interhemispheric weight share %.3f" % ((S>0).mean(), S[:34, 34:].sum() / S.sum()))
Wl, Cl=hemi("lh")
Wr, Cr=hemi("rh")
W=np.zeros((68, 68))
W[:34, :34]=Wl
W[34:, 34:]=Wr
W/=W.sum(1).mean()#mean weighted degree 1
np.savez(os.path.join(options.save_path, "graph_dk68.npz"), W=W, nodes=np.array(NODES), xyz=np.vstack([Cl, Cr]))
deg=(W>0).sum(1)
print("surface: edges", int((W>0).sum() / 2), "degree min/median/max", deg.min(), np.median(deg), deg.max())
