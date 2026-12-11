"""Brain graphs: cortical surface, homotopic edges, structural connectome and degree-preserving null graphs."""
import numpy as np

import torch

from scipy.sparse.csgraph import connected_components

def laplacian(W):
	"""Graph Laplacian D - W of W normalised to mean degree 1 (torch, float32)."""
	W=torch.tensor(W, dtype=torch.float32)
	W=W / W.sum(1).mean()
	return torch.diag(W.sum(1)) - W

def rewire_global(W, seed, n_swap_per_edge=10):
	"""Degree- and weight-preserving rewiring over the whole graph (double-edge swaps), retried until the graph stays connected."""
	rng=np.random.default_rng(seed)
	W=np.array(W, dtype=float)
	n=len(W)
	iu=np.triu_indices(n, 1)
	E0=[(int(u), int(v), float(W[u, v])) for u, v in zip(*iu) if W[u, v]>0]
	for _ in range(200):
		E=list(E0)
		S={frozenset((u, v)) for u, v, _w in E}
		for _ in range(n_swap_per_edge * len(E)):
			i, j=rng.choice(len(E), 2, replace=False)
			(u, v, w1), (x, y, w2)=E[i], E[j]
			if(rng.random()<0.5):
				x, y=y, x
			if(len({u, v, x, y})<4 or frozenset((u, y)) in S or frozenset((x, v)) in S):
				continue
			S-={frozenset((u, v)), frozenset((x, y))}
			S|={frozenset((u, y)), frozenset((x, v))}
			E[i], E[j]=(u, y, w1), (x, v, w2)
		H=np.zeros_like(W)
		for u, v, w in E:
			H[u, v]=H[v, u]=w
		if(connected_components(H>0)[0]==1):
			return H
	raise RuntimeError("global rewiring kept disconnecting the graph")

def rewire(W, nodes, seed, n_swap_per_edge=10):
	"""Degree- and weight-preserving rewiring of the surface graph within each hemisphere (double-edge swaps; each edge keeps its weight),
	retried until both hemispheres stay connected."""
	rng=np.random.default_rng(seed)
	W=np.array(W, dtype=float)
	out=np.zeros_like(W)
	for hemi in ("lh_", "rh_"):
		ix=np.array([i for i, n in enumerate(nodes) if n.startswith(hemi)])
		E0=[(ix[a], ix[b], W[ix[a], ix[b]]) for a in range(len(ix)) for b in range(a + 1, len(ix)) if W[ix[a], ix[b]]>0]
		for _ in range(200):
			E=list(E0)
			S={frozenset((u, v)) for u, v, _w in E}
			for _ in range(n_swap_per_edge * len(E)):
				i, j=rng.choice(len(E), 2, replace=False)
				(u, v, w1), (x, y, w2)=E[i], E[j]
				if(rng.random()<0.5):
					x, y=y, x
				if(len({u, v, x, y})<4 or frozenset((u, y)) in S or frozenset((x, v)) in S):
					continue
				S-={frozenset((u, v)), frozenset((x, y))}
				S|={frozenset((u, y)), frozenset((x, v))}
				E[i], E[j]=(u, y, w1), (x, v, w2)
			H=np.zeros((len(W), len(W)))
			for u, v, w in E:
				H[u, v]=H[v, u]=w
			if(connected_components(H[np.ix_(ix, ix)]>0)[0]==1):
				out+=H
				break
		else:
			raise RuntimeError("rewiring kept disconnecting the hemisphere")
	return out

def graph_W(W, nodes, graph="surface", sc_path=None):
	"""Adjacency for a graph name.
	surface          the input W (cortical surface adjacency, two disconnected hemispheres)
	homotopic        W + an edge lh_X <-> rh_X for every region pair, weight = median non-zero edge weight
	homotopic_rw<N>  surface rewired within hemispheres (seed N) + the same homotopic edges
	sc               group structural connectome from sc_path (npz with W and nodes in the same order)
	sc_rw<N>         structural connectome rewired globally (seed N)"""
	W=np.array(W, dtype=float)
	if(graph.startswith("homotopic_rw")):
		W0=graph_W(W, nodes, "homotopic") - W
		return rewire(W, nodes, int(graph[len("homotopic_rw"):])) + W0
	if(graph.startswith("sc")):
		S=np.load(sc_path, allow_pickle=True)
		assert [str(n) for n in S["nodes"]]==list(nodes), "structural connectome node order differs"
		Ws=np.array(S["W"], dtype=float)
		Ws=(Ws + Ws.T) / 2
		np.fill_diagonal(Ws, 0.)
		return rewire_global(Ws, int(graph[len("sc_rw"):])) if graph.startswith("sc_rw") else Ws
	if(graph=="homotopic"):
		w=float(np.median(W[W>0]))
		ix={n: i for i, n in enumerate(nodes)}
		for n, i in ix.items():
			if(n.startswith("lh_") and "rh_" + n[3:] in ix):
				j=ix["rh_" + n[3:]]
				W[i, j]=W[j, i]=w
	return W
