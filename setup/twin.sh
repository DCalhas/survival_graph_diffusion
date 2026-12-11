#!/usr/bin/bash

source ${ENVNAME}/bin/activate

uv pip install torchdiffeq==0.2.5 lifelines==0.30.3 scikit-learn==1.7.2 statsmodels==0.14.2
