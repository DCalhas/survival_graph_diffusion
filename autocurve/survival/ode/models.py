"""Rate-map ODE: regional tau c, amyloid a and log volume ratio u on a brain graph, coupled to a current-value log-hazard.
dc/dt = -kappa L c + rho_c e^{m_c} (1 + g_a a) c (1 - c / K_c) + beta c (e^u - 1), da/dt = rho_a a (1 - a / K_a), du/dt = growth law ("linear" or "paola")
log h(t) = b + b_t t + sum_m s_m . Q^T (x_m(t) / sigma_m); m_c, m_u are per-participant log-rate maps set at t = 0 by the rate head."""
import numpy as np

import torch

import torch.nn as nn

import torch.nn.functional as F

from torchdiffeq import odeint

K_MODES, N_PC, M_CLAMP=10, 32, 3.
RE_K_TRAIN, RE_K_PRED=4, 32
EPS_CR=0.02
EIG_EPS, LOGW_LO, LOGW_HI, D_CAP, GRAD_CLIP=1e-5, -10., 3., 4., 10.
FLOOR_FULL, FLOOR_FULLW, RIDGE_FULLW=1e-3, 1e-1, 1e-3

def softplus_inv(x):
	return x + torch.log(-torch.expm1(-x))

def log1mexp(x):
	"""log(1 - exp(-x)) for x > 0, numerically stable."""
	return torch.where(x>0.6931, torch.log1p(-torch.exp(-x)), torch.log(-torch.expm1(-x)))

def gaussian_nll_per_patient(pred, obs, mask, log_sd):
	"""Mean NLL over each participant's observed entries, then mean over participants with >= 1 observation."""
	nll=0.5 * (((pred - obs) / log_sd.exp()) ** 2 + 2 * log_sd) * mask
	n=mask.flatten(1).sum(1)
	has=n>0
	return (nll.flatten(1).sum(1)[has] / n[has]).mean() if has.any() else pred.sum() * 0

class EighStable(torch.autograd.Function):
	"""Batched symmetric eigendecomposition with a broadened backward: F_ij = (lam_j - lam_i) / ((lam_j - lam_i)^2 + EIG_EPS), equal to
	the exact gradient for well separated eigenvalues and bounded for (near-)degenerate pairs."""
	@staticmethod
	def forward(ctx, A):
		lam, V=torch.linalg.eigh(A)
		ctx.save_for_backward(lam, V)
		return lam, V

	@staticmethod
	def backward(ctx, g_lam, g_V):
		lam, V=ctx.saved_tensors
		Vt=V.transpose(-1, -2)
		G=torch.zeros_like(V)
		if(g_V is not None):
			D=lam[..., None, :] - lam[..., :, None]
			Fm=D / (D * D + EIG_EPS)
			Fm=Fm - torch.diag_embed(torch.diagonal(Fm, dim1=-2, dim2=-1))
			G=Fm * (Vt @ g_V)
		if(g_lam is not None):
			G=G + torch.diag_embed(g_lam)
		gA=V @ G @ Vt
		return 0.5 * (gA + gA.transpose(-1, -2))

class RateMapODE(nn.Module):
	"""d_e: rate-head input size (0 = population rates); variants: fb, r_scale (slope), rhead, law, dmode, re, gmode."""

	def __init__(self, L, K_c, K_a, d_e, x_scale, fb, k=K_MODES, r_scale=None, rhead=False, law="linear", c_cr0=0.8, dmode=None, re=False, gmode=None):
		super().__init__()
		lam, Q=torch.linalg.eigh(L)
		self.register_buffer("L", L)
		self.register_buffer("Q", Q)
		self.K_c, self.K_a, self.R=K_c, K_a, L.shape[0]
		init={"kappa": 0.05, "rho_c": 0.1, "g_a": 0.5, "beta": 0.1, "rho_a": 0.05, "k": 0.02, "lam_r": 0.005}
		self.raw=nn.ParameterDict({n: nn.Parameter(softplus_inv(torch.tensor(float(v)))) for n, v in init.items() if n!="lam_r"})
		self.raw_lam_r=nn.Parameter(softplus_inv(torch.full((self.R,), init["lam_r"])))
		self.s=nn.Parameter(torch.zeros(3, self.R))
		self.b_t=nn.Parameter(torch.zeros(()))
		self.head=nn.Linear(0, 1)#only its bias b is used
		self.clin=nn.Linear(0, 1, bias=False)
		self.fb, self.cv=fb, True
		self.g_c=nn.Parameter(torch.zeros(()))
		self.g_u=nn.Parameter(torch.zeros(()))
		self.register_buffer("eta_bar", torch.zeros(()))
		self.register_buffer("x_scale", torch.as_tensor(x_scale, dtype=torch.float32))
		self.register_buffer("Qk", self.Q[:, :k].clone())#eigh: ascending eigenvalues, smoothest modes first
		self.d_e, self.k=d_e, k
		self.rhead=bool(rhead and d_e)
		self.A=nn.Linear(d_e, 2 * k, bias=False) if d_e and not self.rhead else None
		if(self.A is not None):
			nn.init.zeros_(self.A.weight)
		self._m=None
		self.law=law
		if(law=="paola"):
			self.raw_tauhat=nn.Parameter(softplus_inv(torch.tensor(1.0)))
			self.raw_gamma=nn.Parameter(torch.logit(torch.tensor(0.1)))
			self.raw_ccr=nn.Parameter(torch.logit(torch.tensor(float(c_cr0))))
		self.dmode=dmode
		if(dmode is not None):
			assert dmode in ("dfb", "dfbL", "tied", "sep") and not fb
			self.register_buffer("lam", torch.diagonal(self.Q.T @ self.L @ self.Q).clone())
			if(dmode in ("dfb", "dfbL", "tied")):
				self.raw_gd=nn.Parameter(torch.zeros(()))#amplitude 2 tanh(raw): pace in [e^-2, e^2]
			else:
				self.d=nn.Parameter(torch.zeros(k))
		self.gmode=gmode
		self._gQ=self._gL=self._glam=None
		if(gmode is not None):
			assert gmode in ("eig", "full", "fullw") and d_e and not fb and dmode is None and not re and r_scale is None
			lam0=torch.diagonal(self.Q.T @ self.L @ self.Q).clone()
			self.register_buffer("lam0", lam0)
			if(gmode=="eig"):
				self.G=nn.Linear(d_e, self.R)
				nn.init.zeros_(self.G.weight)
				nn.init.zeros_(self.G.bias)
			else:
				iu=torch.triu_indices(self.R, self.R, 1)
				self.register_buffer("iu", iu)
				W0=(-self.L)[iu[0], iu[1]]
				floor=(FLOOR_FULLW if gmode=="fullw" else FLOOR_FULL) * float(W0[W0>0].median())
				omega0=torch.log(W0.clamp_min(floor))
				self.register_buffer("omega0", omega0)
				self.G=nn.Linear(d_e, iu.shape[1])
				nn.init.zeros_(self.G.weight)
				with torch.no_grad():
					self.G.bias.copy_(omega0)
		else:
			self.G=None
		self.re=bool(re)
		if(self.re):
			assert not fb and dmode is None
			self.log_re_sd=nn.Parameter(torch.log(torch.full((2,), 0.1)))
		self._eps=None
		self.slope=r_scale is not None
		if(self.slope):
			assert not fb, "slope models have no feedback"
			self.register_buffer("r_scale", torch.as_tensor(r_scale, dtype=torch.float32))
			self.r=nn.Parameter(torch.zeros(2, self.R))
		self.Ar, self._dr=None, None
		if(self.rhead):
			assert self.slope, "rhead needs the slope term"
			self.Ar=nn.Linear(d_e, 2 * k, bias=False)
			nn.init.zeros_(self.Ar.weight)

	def p(self, n):
		return F.softplus(self.raw[n])

	def atrophy(self, c, u, mu):
		"""du/dt without the feedback pace. paola: volume ratio e^u = (1 + g)^3 and g' = (1 / tau_hat)(1 + g)(1 - (1 + g) / beta), so
		du/dt = (3 / tau_hat) e^{m_u} (1 - e^{u / 3} / beta(c~)), beta = 1 - gamma softplus_eps(c~ - c_cr) / (1 - c_cr), c~ = c / K_c."""
		if(self.law!="paola"):
			return -(F.softplus(self.raw_lam_r) + self.p("k") * c) * mu
		ccr, gam=torch.sigmoid(self.raw_ccr), torch.sigmoid(self.raw_gamma)
		exc=EPS_CR * F.softplus((c / self.K_c - ccr) / EPS_CR)
		beta=(1 - gam * exc / (1 - ccr)).clamp_min(0.05)
		return 3. * mu / F.softplus(self.raw_tauhat) * (1 - torch.exp(u / 3.) / beta)

	def diffusion(self, c, eta, Lam):
		"""kappa-free diffusion operator applied to c (B, R).
		dfb: pace_i(t) = exp(2 tanh(g) tanh(eta_i(t) - eta_bar)); dfbL: exp(2 tanh(g) tanh(Lam_i(t)));
		tied: modes scaled by exp(2 tanh(g) tanh(s_c / 0.01)); sep: modes 1..k scaled by exp(clip(d, -2, 2))."""
		if(self.dmode in ("dfb", "dfbL")):
			x=(eta - self.eta_bar) if self.dmode=="dfb" else Lam
			return (c @ self.L) * torch.exp(2 * torch.tanh(self.raw_gd) * torch.tanh(x))[:, None]
		if(self.dmode=="tied"):
			w=self.lam * torch.exp(2 * torch.tanh(self.raw_gd) * torch.tanh(self.s[0] / 0.01))
		else:
			w=self.lam * torch.cat([torch.exp(self.d.clamp(-2., 2.)), torch.ones(self.R - self.k, device=c.device)])
		return ((c @ self.Q) * w) @ self.Q.T

	def derivs(self, c, a, u):
		"""Right-hand side without the feedback pace (slope models)."""
		mc, mu=torch.exp(self._m[:, 0]), torch.exp(self._m[:, 1])
		dc=-self.p("kappa") * c @ self.L + self.p("rho_c") * mc * (1 + self.p("g_a") * a) * c * (1 - c / self.K_c) + self.p("beta") * c * torch.expm1(u)
		da=self.p("rho_a") * a * (1 - a / self.K_a)
		du=self.atrophy(c, u, mu)
		return dc, da, du

	def hazard_slope(self, dc, du):
		r=self.r if self._dr is None else self.r + self._dr
		return (((torch.stack([dc, du], -2) / self.r_scale[:, None]) @ self.Q) * r).sum((-2, -1))

	def slope_maps(self, e):
		"""Per-participant deviation of the slope weights in the k smoothest spectral coefficients."""
		th=self.Ar(e).view(-1, 2, self.k)
		return F.pad(th, (0, self.R - self.k))

	def set_graph(self, e):
		"""Participant graph from the input e (B, d_e). eig: eigenvalues on the anatomical modes. full: W_i (symmetric, zero diagonal,
		log-weights clipped), mean degree 1, max degree capped at D_CAP, L_i = D_i - W_i, eigenvectors sign-aligned to the anatomical modes."""
		if(self.gmode=="eig"):
			self._glam=self.lam0 * torch.exp(self.G(e).clamp(-M_CLAMP, M_CLAMP))
			self._gQ=self._gL=None
			return
		B, R=e.shape[0], self.R
		W=torch.zeros(B, R, R, device=e.device, dtype=e.dtype)
		W[:, self.iu[0], self.iu[1]]=torch.exp(self.G(e).clamp(LOGW_LO, LOGW_HI))
		W=W + W.transpose(-1, -2)
		d=W.sum(-1)
		W=W / d.mean(-1)[:, None, None]
		d=W.sum(-1)
		W=W * (D_CAP / d.max(-1).values).clamp(max=1.)[:, None, None]
		L=torch.diag_embed(W.sum(-1)) - W
		lam, V=EighStable.apply(L)
		sgn=torch.sign((V * self.Q[None]).sum(-2)).detach()
		sgn=torch.where(sgn==0, torch.ones_like(sgn), sgn)
		self._gL, self._glam, self._gQ=L, lam, V * sgn[:, None, :]

	def Qp(self, B=None):
		"""Basis of the hazard and rate maps: participant-specific (B, R, R) for the full-graph models, else anatomical."""
		if(self.gmode in ("full", "fullw") and self._gQ is not None and (B is None or self._gQ.shape[0]==B)):
			return self._gQ
		return self.Q

	def rate_maps(self, e):
		if(self.gmode is not None):
			self.set_graph(e)
		if(self.A is None):
			return torch.zeros(e.shape[0], 2, self.R, device=e.device)
		th=self.A(e).view(-1, 2, self.k)
		Q=self.Qp(e.shape[0])
		Qk=Q[..., :, :self.k] if Q.dim()==3 else self.Qk
		return (th @ Qk.transpose(-1, -2)).clamp(-M_CLAMP, M_CLAMP)#(B, 2, R): tau growth, atrophy

	def hazard_state(self, x):
		"""x: (..., 3, R) regional states -> sum_m s_m . Q^T x_m / sigma_m."""
		Q=self.Qp(x.shape[-3] if x.dim()>=3 else None)
		if(Q.dim()==3 and x.dim()<3):
			Q=self.Q
		return (((x / self.x_scale[:, None]) @ Q) * self.s).sum((-2, -1))

	def eta_path(self, Y, t_grid):
		"""Log-hazard at every output time of a solution Y (T, B, 3R + 2)."""
		R=self.R
		x=torch.stack([Y[..., :R], Y[..., R:2 * R], Y[..., 2 * R:3 * R]], -2)
		eta=Y[..., 3 * R] + self.b_t * t_grid[:, None] + self.hazard_state(x)
		if(self.slope):
			dc, _, du=self.derivs(Y[..., :R], Y[..., R:2 * R], Y[..., 2 * R:3 * R])
			eta=eta + self.hazard_slope(dc, du)
		return eta

	def forward(self, t, y):
		R=self.R
		c, a, u=y[:, :R], y[:, R:2 * R], y[:, 2 * R:3 * R]
		if(self.slope):
			dc, da, du=self.derivs(c, a, u)
			eta=y[:, 3 * R] + self.b_t * t + self.hazard_state(torch.stack([c, a, u], 1)) + self.hazard_slope(dc, du)
			return torch.cat([dc, da, du, torch.zeros_like(eta)[:, None], torch.exp(eta.clamp(max=8.))[:, None]], 1)
		eta=y[:, 3 * R] + self.b_t * t + self.hazard_state(torch.stack([c, a, u], 1))
		z=(eta - self.eta_bar).clamp(-8., 8.)[:, None] if self.fb else torch.zeros_like(eta)[:, None]
		pc, pu=torch.exp(self.g_c * z), torch.exp(self.g_u * z)
		mc, mu=torch.exp(self._m[:, 0]), torch.exp(self._m[:, 1])
		g1=self.p("rho_c") * mc * (1 + self.p("g_a") * a) * c * (1 - c / self.K_c) * pc
		g2=self.p("beta") * c * torch.expm1(u)
		if(self.gmode=="eig"):
			dc=-self.p("kappa") * (((c @ self.Q) * self._glam) @ self.Q.T) + g1 + g2
		elif(self.gmode in ("full", "fullw")):
			dc=-self.p("kappa") * torch.einsum("br,brs->bs", c, self._gL) + g1 + g2
		elif(self.dmode is None):
			dc=-self.p("kappa") * c @ self.L + g1 + g2
		else:
			dc=-self.p("kappa") * self.diffusion(c, eta, y[:, 3 * R + 1]) + g1 + g2
		da=self.p("rho_a") * a * (1 - a / self.K_a)
		du=self.atrophy(c, u, mu) * pu
		return torch.cat([dc, da, du, torch.zeros_like(eta)[:, None], torch.exp(eta.clamp(max=8.))[:, None]], 1)

	def _solve_det(self, c0, a0, z, t_grid, method, options, eps=None):
		B=c0.shape[0]
		self._m=self.rate_maps(z) + (eps[:, :, None] if eps is not None else 0.)
		self._dr=self.slope_maps(z) if self.rhead else None
		eta0=self.head.bias.expand(B)
		y0=torch.cat([c0, a0, torch.zeros(B, self.R, device=c0.device), eta0[:, None], torch.zeros(B, 1, device=c0.device)], 1)
		return odeint(self, y0, t_grid, method=method, options=options)

	def solve_samples(self, c0, a0, z, t_grid, eps, method="rk4", options=None):
		"""K draws of the participant log-rates, eps (K, B, 2); returns (T, K, B, D)."""
		K, B=eps.shape[:2]
		rep=lambda x: x.repeat(K, 1)
		Y=self._solve_det(rep(c0), rep(a0), rep(z), t_grid, method, options, eps.reshape(K * B, 2))
		return Y.reshape(Y.shape[0], K, B, -1)

	def solve(self, c0, a0, z, x_clin, t_grid, adjoint=False, method="rk4", options=None):
		"""z: (B, d_e) rate-head input (or (B, 0)); x_clin unused. With random rates, the marginal over RE_K_PRED fixed prior draws: states
		averaged over draws and the cumulative hazard returned as -log E[exp(-Lam)]."""
		if(not self.re):
			return self._solve_det(c0, a0, z, t_grid, method, options)
		g=torch.Generator().manual_seed(0)
		B=c0.shape[0]
		eps=(torch.randn(RE_K_PRED, B, 2, generator=g).to(c0.device) * torch.exp(self.log_re_sd))
		Y=self.solve_samples(c0, a0, z, t_grid, eps, method, options)
		R=self.R
		Ym=Y.mean(1)
		Lam=Y[..., 3 * R + 1]
		Ym[..., 3 * R + 1]=-torch.log(torch.exp(-Lam).mean(1).clamp_min(1e-12))
		return Ym
