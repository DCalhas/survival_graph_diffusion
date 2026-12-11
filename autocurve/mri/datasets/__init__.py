import warnings

from autocurve.mri.datasets.base import _Dataset

warnings.warn("Update your code to have DatasetADNI instead of DatasetMRI in every script. remove this warning at autocurve.mri.datasets.__init__")
from autocurve.mri.datasets._adni import DatasetMRI as DatasetMRI
from autocurve.mri.datasets._adni import DatasetMRI as DatasetADNI
from autocurve.mri.datasets._ppmi import DatasetMRI as DatasetPPMI
from autocurve.mri.datasets._regional import build_adni_regional, build_nacc_regional, landmark_features_adni, landmark_features_nacc, events, dk_columns, amyloid_fbp_equivalent, pick_landmark_images, adni_landmark_tau_images, nacc_landmark_tau_images, NEXT_DEMENTIA, NEXT_STAGE, FEATURE_COLS
