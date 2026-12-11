from autocurve.rna.lookup import GENE_LOOKUP

from autocurve.rna.wgcna import WGCNA

from autocurve.rna.utils import get_topk_genes

import torch as _torch
import warnings as _warnings
if _torch.cuda.is_available():
	try:
		from autocurve.rna import models
	except Exception as _e:
		_warnings.filterwarnings("default")
		_warnings.warn(
			"autocurve.rna.models is not available due to optional dependency issues "
			f"({type(_e).__name__}: {_e})."
		)
		_warnings.filterwarnings("ignore")
else:
	_warnings.filterwarnings("default")
	_warnings.warn("Your machine does not have a GPU or it was not recognized. For this reason the autocurve.rna.models module is not available.")
	_warnings.filterwarnings("ignore")

from autocurve.rna import datasets