# Copyright 2025, the PortPy Authors
#
# Licensed under the Apache License, Version 2.0 with the Commons Clause restriction.
# You may obtain a copy of the Apache 2 License at:
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# ----------------------------------------------------------------------
# Commons Clause Restriction Notice:
# PortPy is licensed under Apache 2.0 with the Commons Clause.
# You may use, modify, and share the code for non-commercial
# academic and research purposes only.
# Commercial use - including offering PortPy as a service,
# or incorporating it into a commercial product - requires
# a separate commercial license.
# ----------------------------------------------------------------------

import numpy as np


def get_dose_mae(dose_ref: np.ndarray, dose_eval: np.ndarray, mask: np.ndarray = None) -> float:
    """
    Mean absolute error between two dose distributions over the voxels in mask.

    The mask IS the metric. The same two dose distributions give very different
    values depending on which voxels are averaged over, so the region is always
    passed in explicitly rather than assumed.

    :param dose_ref: reference dose, any shape
    :param dose_eval: evaluated dose, same shape as dose_ref
    :param mask: boolean or 0/1 mask selecting the voxels to average over.
        None averages over every voxel.
    :return: mean absolute error in the units of the input dose. 0.0 if the mask is empty

    :Example:
    >>> mae = get_dose_mae(dose_gt_3d, dose_pred_3d, mask=body_mask_3d)
    """
    dose_ref = np.asarray(dose_ref)
    dose_eval = np.asarray(dose_eval)
    if mask is None:
        mask = np.ones(dose_ref.shape, dtype=bool)
    mask = np.asarray(mask) > 0
    if not mask.any():
        return 0.0
    return float(np.mean(np.abs(dose_ref[mask] - dose_eval[mask])))


def get_total_dose_mae(dose_ref: np.ndarray, dose_eval: np.ndarray, body_mask: np.ndarray,
                       ptv_mask: np.ndarray, prescription_gy: float) -> float:
    """
    MAE for the total dose prediction task, as reported in the PortPy.AI paper.

    Both doses are first scaled by prescription_gy / D97 of the reference dose in
    the PTV, and the error is then averaged over the BODY voxels where either
    dose is non zero. Doses are on the full CT grid, not on the network's
    cropped grid.

    :param dose_ref: reference (planned) dose on the CT grid, in Gy
    :param dose_eval: predicted or optimized dose on the same grid, in Gy
    :param body_mask: BODY structure mask on the same grid
    :param ptv_mask: PTV structure mask on the same grid, used only for D97
    :param prescription_gy: prescription dose in Gy
    :return: mean absolute error in Gy. np.nan if the PTV mask is empty

    :Example:
    >>> mae = get_total_dose_mae(dose_gt_3d, dose_pred_3d,
    >>>                          body_mask=structs.get_structure_mask_3d('BODY'),
    >>>                          ptv_mask=structs.get_structure_mask_3d('PTV'),
    >>>                          prescription_gy=60)
    """
    dose_ref = np.asarray(dose_ref)
    dose_eval = np.asarray(dose_eval)
    ptv_dose = dose_ref[np.asarray(ptv_mask) > 0]
    if ptv_dose.size == 0:
        return np.nan

    d97_ref = np.percentile(ptv_dose, 3.0)
    scale = prescription_gy / (d97_ref + 1e-5)
    dose_ref = dose_ref * scale
    dose_eval = dose_eval * scale

    mask = ((dose_ref > 0) | (dose_eval > 0)) & (np.asarray(body_mask) > 0)
    return get_dose_mae(dose_ref, dose_eval, mask=mask)


def get_beamlet_dose_mae(dose_ref: np.ndarray, dose_eval: np.ndarray,
                         body_mask: np.ndarray) -> float:
    """
    MAE for the beamlet dose prediction task, as reported in the PortPy.AI paper.

    Averaged over the BODY voxels of the beamlet patch, with no dose scaling.
    Averaging instead over the voxels where the reference beamlet dose is non
    zero gives a roughly two times larger value, because that region is a small
    and hot subset of the body.

    :param dose_ref: reference beamlet dose, one column of the influence matrix
    :param dose_eval: predicted beamlet dose, same shape as dose_ref
    :param body_mask: BODY mask on the same grid
    :return: mean absolute error in the units of the input dose

    :Example:
    >>> mae = get_beamlet_dose_mae(beamlet_gt, beamlet_pred, body_mask=body_mask)
    """
    return get_dose_mae(dose_ref, dose_eval, mask=body_mask)