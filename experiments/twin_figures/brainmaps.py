"""Regional brain maps on the MNI152 2 mm DKT parcellation (each brain voxel filled with its nearest cortical region), map grids with one
colourbar axis per column group, and the figure-data export: per figure the drawn regional values (npz) and the layout (json)."""
import os

import json

import numpy as np

import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy import ndimage

plt.rcParams.update({"font.family": "serif", "font.size": 19, "axes.titlesize": 21, "axes.labelsize": 19, "xtick.labelsize": 17,
	"ytick.labelsize": 17, "legend.fontsize": 17})

DK=["bankssts", "caudalanteriorcingulate", "caudalmiddlefrontal", "corpuscallosum", "cuneus", "entorhinal", "fusiform", "inferiorparietal",
	"inferiortemporal", "isthmuscingulate", "lateraloccipital", "lateralorbitofrontal", "lingual", "medialorbitofrontal", "middletemporal",
	"parahippocampal", "paracentral", "parsopercularis", "parsorbitalis", "parstriangularis", "pericalcarine", "postcentral", "posteriorcingulate",
	"precentral", "precuneus", "rostralanteriorcingulate", "rostralmiddlefrontal", "superiorfrontal", "superiorparietal", "superiortemporal",
	"supramarginal", "frontalpole", "temporalpole", "transversetemporal", "insula"]
LABEL={f"{h}_{n}": (1000 if h=="lh" else 2000) + i + 1 for h in ("lh", "rh") for i, n in enumerate(DK)}
BINS=[(0, 1, "≤1 y"), (1, 2, "1–2 y"), (2, 3, "2–3 y"), (3, 99, ">3 y")]
SL=[("axial", 2, 34), ("axial", 2, 48), ("sagittal", 0, 25)]
FS=dict(header=22, row=20, cbar=18, tick=16)
FS_LARGE=dict(header=28, row=26, cbar=24, tick=21)

REC={}#id(fig) -> recorded grid, panels and values

def atlas(path, nodes):
	"""Display atlas: DKT labels with every brain voxel filled with its nearest cortical region, brain mask, crops and aspect ratios of SL."""
	A=np.load(path)
	dkt=A["dkt"]
	idx=ndimage.distance_transform_edt(~(dkt>=1000), return_distances=False, return_indices=True)
	dkt=np.where(A["brain"], dkt[tuple(idx)], 0)
	bg=A["brain"].astype(float)
	crop=[]
	for _, axis, k in SL:
		r, c=np.where(np.rot90(np.take(bg>0, k, axis=axis)))
		crop.append((slice(r.min(), r.max() + 1), slice(c.min(), c.max() + 1)))
	return dict(dkt=dkt, bg=bg, nodes=[str(n) for n in nodes], crop=crop, aspect=[(c.stop - c.start) / (r.stop - r.start) for r, c in crop])

def save_atlas(At, out):
	lab=np.array([LABEL.get(n, 0) for n in At["nodes"]])
	np.savez_compressed(os.path.join(out, "atlas.npz"), dkt=At["dkt"].astype(np.int16), brain=(At["bg"]>0), nodes=np.array(At["nodes"]), node_label=lab,
		slices=np.array([[a, k] for _, a, k in SL]), slice_names=np.array([s for s, _, _ in SL]))

def to_volume(values, nodes, dkt):
	V=np.full(dkt.shape, np.nan, np.float32)
	for v, n in zip(values, nodes):
		if(LABEL.get(n) is not None):
			V[dkt==LABEL[n]]=v
	return V

def draw(At, ax, V, q, cmap, vmin, vmax, bg="white"):
	"""Slice q of SL, cropped to the brain; bg = colour outside the brain."""
	r, c=At["crop"][q]
	_, axis, k=SL[q]
	img=np.rot90(np.take(V, k, axis=axis))[r, c]
	cm=plt.get_cmap(cmap).copy()
	cm.set_bad(bg)
	im=ax.imshow(np.ma.masked_invalid(img), cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
	ax.axis("off")
	return im

def map_grid(At, nrow, ngroups, figsize, fs=FS, head=0.0, gap=0.25):
	"""GridSpec with, per column group, 3 slice axes (widths = slice aspect ratios) + 1 colourbar axis. figsize = (width, None) sets the
	height from the aspect ratios; head = extra inches for headers; fs = font sizes of headers, row labels, colourbar labels and ticks."""
	wr=[]
	for g in range(ngroups):
		wr+=At["aspect"] + [0.07] + ([gap] if g<ngroups - 1 else [])
	W, H=figsize
	if(H is None):
		H=nrow * (0.86 * W / sum(wr)) + head + 0.4
	fig=plt.figure(figsize=(W, H))
	gs=fig.add_gridspec(nrow, len(wr), width_ratios=wr)
	axes=[[[fig.add_subplot(gs[r, g * 5 + q]) for q in range(3)] for g in range(ngroups)] for r in range(nrow)]
	caxes=[[fig.add_subplot(gs[r, g * 5 + 3]) for g in range(ngroups)] for r in range(nrow)]
	for g in range(ngroups - 1):
		for r in range(nrow):
			fig.add_subplot(gs[r, g * 5 + 4]).axis("off")
	REC[id(fig)]=dict(At=At, grid=dict(nrow=nrow, ngroups=ngroups, width=figsize[0], height=figsize[1], head=head, gap=gap, figsize_actual=list(fig.get_size_inches())),
		FS=dict(fs), panels=[], vals=[], pos={id(a): (r, g) for r, row in enumerate(axes) for g, axs in enumerate(row) for a in axs})
	return fig, axes, caxes

def draw_map(axs, cax, vals, cmap, vmin, vmax, cbar_label, header=None, row_label=None):
	R=REC[id(axs[0].figure)]
	At, fs=R["At"], R["FS"]
	V=to_volume(vals, At["nodes"], At["dkt"])
	im=None
	for q, ax in enumerate(axs):
		im=draw(At, ax, V, q, cmap, vmin, vmax)
	if(cax is not None):
		cb=plt.colorbar(im, cax=cax)
		cb.set_label(cbar_label, fontsize=fs["cbar"])
		cb.ax.tick_params(labelsize=fs["tick"])
	if(header):
		axs[1].set_title(header, fontsize=fs["header"], weight="bold")
	if(row_label):
		axs[0].text(-0.08, 0.5, row_label, rotation=90, ha="right", va="center", fontsize=fs["row"], transform=axs[0].transAxes)
	r, g=R["pos"][id(axs[0])]
	R["panels"].append(dict(row=r, group=g, cmap=cmap, vmin=float(vmin), vmax=float(vmax), colorbar=cax is not None, cbar_label=cbar_label,
		header=header, row_label=row_label))
	R["vals"].append(np.asarray(vals, np.float32))
	return im

def save(fig, name, out, tight=None):
	"""tight_layout, then <name>.npz (vals: one row of regional values per drawn map), <name>.json (grid, font sizes, panels, annotations
	other than headers and row labels) and pdf/<name>.pdf."""
	fig.tight_layout(**(tight or {}))
	R=REC.pop(id(fig))
	texts=[]
	for ax in fig.axes:
		if(id(ax) in R["pos"]):
			r, g=R["pos"][id(ax)]
			q=[id(x) for x in fig.axes if R["pos"].get(id(x))==(r, g)].index(id(ax))
			lab={p["row_label"] for p in R["panels"] if (p["row"], p["group"])==(r, g)}
			texts+=[dict(row=r, group=g, slice=q, text=t.get_text(), x=t.get_position()[0], y=t.get_position()[1], fontsize=t.get_fontsize())
				for t in ax.texts if t.get_text() not in lab]
	np.savez_compressed(os.path.join(out, f"{name}.npz"), vals=np.stack(R["vals"]))
	with open(os.path.join(out, f"{name}.json"), "w") as f:
		f.write(json.dumps(dict(figure=name, grid=R["grid"], FS=R["FS"], panels=R["panels"], texts=texts, tight_layout=tight or {}), indent=1))
	os.makedirs(os.path.join(out, "pdf"), exist_ok=True)
	fig.savefig(os.path.join(out, "pdf", f"{name}.pdf"))
	plt.close(fig)
	print("exported", name, len(R["vals"]), "maps", flush=True)

def regional_table(runs):
	"""Per modality and horizon bin: per-region mean errors of model, persistence and population slope (participant means first) and n."""
	recs=[]
	for F in runs:
		for i in range(len(F["rid"])):
			o=F["obs"][i]
			ok=np.isfinite(o)
			b=next(k for k, (lo, hi, _) in enumerate(BINS) if lo<F["t"][i]<=hi or (k==0 and F["t"][i]<=hi))
			rec=dict(rid=int(F["rid"][i]), mod=str(F["mod"][i]), bin=b)
			for key in ["model", "persistence", "pop_slope"]:
				err=np.where(ok, F[key][i] - o, np.nan)
				rec[key + "_abs"]=np.abs(err)
				rec[key + "_signed"]=err
			recs.append(rec)
	R=pd.DataFrame(recs)
	agg={}
	for (mod, b), g in R.groupby(["mod", "bin"]):
		per={k: np.vstack(g.groupby("rid")[k].apply(lambda s: np.nanmean(np.vstack(s), 0)).values) for k in
			["model_abs", "persistence_abs", "pop_slope_abs", "model_signed"]}
		agg[(mod, b)]=dict(n=per["model_abs"].shape[0], **{k: np.nanmean(v, 0) for k, v in per.items()})
	return agg
