import sys

sys.path.append("../../")

import os

import glob

import numpy as np

import nibabel as nb

import torch

import torch.nn.functional as F

import argparse

parser=argparse.ArgumentParser(prog='TwinEmbeddings', description='This script embeds landmark PET SUVR maps (MNI152 2 mm) with frozen encoders: BrainIAC (3D ViT-B, CLS token of the 96^3 z-scored brain) and MedSigLIP (mean image feature of 16 axial slices), incremental over the images already embedded', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-d', '--dataset', type=str, default="adni", help='name of the output (emb_<dataset>_<encoder>.npz)', action='store')
parser.add_argument('-e', '--encoder', type=str, default="brainiac", choices=["brainiac", "medsiglip"], action='store')
parser.add_argument('-S', '--suvr_dir', type=str, required=True, help='SUVR maps <PTID>/<date>_<iid>_<tracer>_suvr.nii.gz (twin_pet_mni mni stage)', action='store')
parser.add_argument('-A', '--atlas', type=str, required=True, help='atlas2mm.npz (MNI152 2 mm brain mask)', action='store')
parser.add_argument('-L', '--list', type=str, required=True, help='image ids to embed (twin_pet_mni landmarks.py)', action='store')
parser.add_argument('-bc', '--brainiac_ckpt', type=str, default=None, help='BrainIAC.ckpt', action='store')
parser.add_argument('-bs', '--brainiac_src', type=str, default=None, help='BrainIAC repository src/ (model.ViTBackboneNet)', action='store')
parser.add_argument('-mp', '--monai_path', type=str, default=None, help='directory with MONAI 1.3.2 for BrainIAC, put first on sys.path', action='store')
parser.add_argument('-m', '--medsiglip', type=str, default="google/medsiglip-448", help='MedSigLIP model id in the HF cache (offline)', action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

device="cuda" if torch.cuda.is_available() else "cpu"
encoder=options.encoder
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))

def load_brainiac():
	sys.path[:0]=[p for p in [options.monai_path, options.brainiac_src] if p]
	from model import ViTBackboneNet
	return ViTBackboneNet(options.brainiac_ckpt).eval().to(device)

def brainiac_embed(m, S, brain):
	"""SUVR inside the brain mask, trilinear resize to 96^3, z-score over non-zero voxels (BrainIAC validation transform), CLS token."""
	x=torch.tensor(np.where(brain, S, 0.), dtype=torch.float32)[None, None].to(device)
	x=F.interpolate(x, size=(96, 96, 96), mode="trilinear", align_corners=False)
	nz=x!=0
	x=torch.where(nz, (x - x[nz].mean()) / (x[nz].std() + 1e-6), x)
	with torch.no_grad():
		return m(x)[0].cpu().numpy()

def load_medsiglip():
	os.environ["HF_HUB_OFFLINE"]="1"
	from transformers import AutoModel, AutoImageProcessor
	return AutoModel.from_pretrained(options.medsiglip).eval().to(device), AutoImageProcessor.from_pretrained(options.medsiglip)

def medsiglip_embed(mp, S, brain):
	"""16 axial slices evenly spaced over the brain extent, SUVR clipped to [0, 3] and scaled to [0, 255], grey -> RGB, mean image feature."""
	m, proc=mp
	zs=np.where(brain.any((0, 1)))[0]
	ks=np.linspace(zs.min(), zs.max(), 16).round().astype(int)
	imgs=[]
	for k in ks:
		sl=np.rot90(np.clip(np.where(brain[:, :, k], S[:, :, k], 0.), 0, 3) / 3 * 255).astype(np.uint8)
		imgs.append(np.stack([sl] * 3, -1))
	inp=proc(images=imgs, return_tensors="pt")
	with torch.no_grad():
		f=m.get_image_features(pixel_values=inp["pixel_values"].to(device))
	return f.mean(0).cpu().numpy()

brain=np.load(options.atlas)["brain"].astype(bool)
want=set(open(options.list).read().split())
print("device", device)
files={os.path.basename(f).split("_")[1]: f for f in glob.glob(os.path.join(options.suvr_dir, "*", "*_suvr.nii.gz"))}
todo=sorted(i for i in want if i in files)
out=os.path.join(options.save_path, f"emb_{options.dataset}_{encoder}.npz")
done=dict(np.load(out, allow_pickle=True)["emb"].item()) if os.path.exists(out) else {}
model=load_brainiac() if encoder=="brainiac" else load_medsiglip()
fn=brainiac_embed if encoder=="brainiac" else medsiglip_embed
n_new=0
for i in todo:
	if(i in done and np.isfinite(done[i]).all()):
		continue
	S=np.nan_to_num(nb.load(files[i]).get_fdata(dtype=np.float32))#NaN voxels -> 0 (NaN maps give all-NaN BrainIAC embeddings)
	done[i]=fn(model, S, brain).astype(np.float32)
	n_new+=1
	if(n_new%25==0):
		np.savez_compressed(out, emb=np.array(done, dtype=object))
np.savez_compressed(out, emb=np.array(done, dtype=object))
print(options.dataset, encoder, "wanted", len(want), "available", len(todo), "embedded total", len(done), "new", n_new, "dim", len(next(iter(done.values()))) if done else None)
