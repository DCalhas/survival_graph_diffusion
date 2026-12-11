"""Plasma -> brain feedback on a frozen rate-map ODE: plasma pTau217 paces tau diffusion and growth, plasma Ab42/40 paces amyloid growth."""
import numpy as np

import torch

from torch.nn.functional import softplus

from torchdiffeq import odeint

from autocurve.survival.ode import CFG

class PlasmaFeedback(torch.nn.Module):
	"""Augmented state [c, a, u, eta, Lam, P(4)]; trainable: plasma compartment and the three feedback strengths (softplus >= 0)."""

	def __init__(self, base):
		super(PlasmaFeedback, self).__init__()
		object.__setattr__(self, "base", base)#not registered: its parameters stay frozen and out of state_dict
		for p in base.parameters():
			p.requires_grad_(False)
		R=base.R
		self.R=R
		self.vt=torch.nn.Parameter(torch.zeros(R))
		self.va=torch.nn.Parameter(torch.zeros(R))
		self.vd=torch.nn.Parameter(torch.zeros(R))
		self.gamma=torch.nn.Parameter(torch.tensor(4.5))
		self.alpha=torch.nn.Parameter(torch.tensor([1.0, -1.0, 1.0, 1.0]))
		self.loglam=torch.nn.Parameter(torch.log(torch.tensor([0.17, 0.15, 0.03, 0.03])))
		self.pbar=torch.nn.Parameter(torch.zeros(4))
		self.rawd=torch.nn.Parameter(torch.full((3,), -4.0))#softplus(-4) ~ 0.018
		self.free_deltas=True

	def deltas(self):
		return softplus(self.rawd) if self.free_deltas else torch.zeros(3)

	def drive(self, c, a, du):
		wt=torch.softmax(self.vt, 0)
		wa=torch.softmax(self.va, 0)
		wd=torch.softmax(self.vd, 0)
		m1=(c @ wt) * (1 + self.gamma * a.mean(-1))
		m2=a @ wa
		m3=(-du) @ wd
		return torch.stack([m1, m2, m3, m3], -1)

	def forward(self, t, y):
		b=self.base
		R=self.R
		c, a, u=y[:, :R], y[:, R:2 * R], y[:, 2 * R:3 * R]
		P=y[:, 3 * R + 2:]
		dk, dc_, da_=self.deltas()
		fkap=(1 + dk * P[:, 0]).clamp(min=0.05)[:, None]
		fgro=(1 + dc_ * P[:, 0]).clamp(min=0.05)[:, None]
		famy=(1 - da_ * P[:, 1]).clamp(min=0.05)[:, None]
		eta=y[:, 3 * R] + b.b_t * t + b.hazard_state(torch.stack([c, a, u], 1))
		mc, mu=torch.exp(b._m[:, 0]), torch.exp(b._m[:, 1])
		dc=-b.p("kappa") * fkap * (c @ b.L) + b.p("rho_c") * mc * (1 + b.p("g_a") * a) * fgro * c * (1 - c / b.K_c) + b.p("beta") * c * torch.expm1(u)
		da=b.p("rho_a") * famy * a * (1 - a / b.K_a)
		du=b.atrophy(c, u, mu)
		dP=self.alpha * self.drive(c, a, du) + torch.exp(self.loglam) * (self.pbar - P)
		return torch.cat([dc, da, du, torch.zeros_like(eta)[:, None], torch.exp(eta.clamp(max=8.))[:, None], dP], 1)

def solve_feedback(fb, Pn, idx, g, P0, method="dopri5", max_steps=2 ** 31 - 1):
	"""Solve the augmented system from the landmark state and plasma P0 (B, 4) on grid g; rk4 uses the fixed step of the twin."""
	b=fb.base
	c0=torch.tensor(np.stack([Pn[i]["tau0"] for i in idx]), dtype=torch.float32)
	a0=torch.tensor(np.stack([Pn[i]["amy0"] for i in idx]), dtype=torch.float32)
	B=len(idx)
	b._m=b.rate_maps(torch.tensor(np.zeros((B, 0), np.float32)))
	b._dr=None
	y0=torch.cat([c0, a0, torch.zeros(B, fb.R), b.head.bias.expand(B)[:, None], torch.zeros(B, 1), P0], 1)
	tg=torch.tensor(g, dtype=torch.float32)
	if(method=="rk4"):
		return odeint(fb, y0, tg, method="rk4", options={"step_size": CFG["step"]})
	return odeint(fb, y0, tg, method=method, rtol=1e-5, atol=1e-6, options={"max_num_steps": max_steps})

def image_targets(Pn, idx, g, tmax):
	"""Index tensors per modality, scored as for the twin: every follow-up up to tmax, nearest grid point."""
	out={}
	for mod, kt, kv in [("tau", "t_tau", "tau"), ("amy", "t_amy", "amy"), ("vol", "t_tau", "vol")]:
		bi, gi, Z=[], [], []
		for b_, i in enumerate(idx):
			tt=np.asarray(Pn[i][kt], float)
			tv=np.asarray(Pn[i][kv], np.float32)
			for j in range(len(tt)):
				if(tt[j]<=tmax):
					bi.append(b_)
					gi.append(int(np.argmin(np.abs(g - tt[j]))))
					Z.append(tv[j])
		out[mod]=(torch.tensor(bi, dtype=torch.long), torch.tensor(gi, dtype=torch.long), torch.tensor(np.stack(Z)) if Z else torch.zeros(0, 68))
	return out

def image_error(Y, tg, mod, R, mae=False, clip=False):
	sl={"tau": slice(0, R), "amy": slice(R, 2 * R), "vol": slice(2 * R, 3 * R)}[mod]
	bi, gi, Z=tg[mod]
	yh=Y[gi, bi][:, sl]
	if(clip):
		yh=yh.clamp(min=0.)
	d=yh - Z
	return d.abs().mean() if mae else (d ** 2).mean()

def plasma_error(Y, pt, R):
	bi, gi, Z, M=pt
	if(len(bi)==0):
		return torch.tensor(0.0)
	d=Y[gi, bi][:, 3 * R + 2:] - Z
	return ((d ** 2) * M).sum() / M.sum().clamp(min=1)
