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
"""
portpy.ai.evaluation -- evaluation metrics for the PortPy.AI benchmark tasks.

Modules:
  evaluation    dose accuracy metrics (MAE) for the beamlet dose and total
                dose prediction tasks

Plan quality of the final deliverable plan is scored separately, with
portpy.photon.Evaluation.get_plan_score.

NOTE: importing this package pulls no torch -- the metrics are pure numpy and
work on saved predictions without a GPU or a checkpoint.
"""

from .evaluation import get_dose_mae, get_total_dose_mae, get_beamlet_dose_mae