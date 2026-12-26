"""A benchmark for ranking candidate infectors from symptom onset times.

The data comes from the OutbreakTrees database (Taube et al., PLOS Biology
2022, CC0); see ``data/SOURCE.md``.

Examples:
    >>> from infectorbench import load_tasks, evaluate, FixedGap
    >>> tasks = load_tasks()
    >>> evaluate(FixedGap(20), tasks[:100], n_boot=0).mrr > 0.2
    True
"""

from .baselines import FixedGap as FixedGap
from .baselines import GaussianSI as GaussianSI
from .baselines import LogNormalSI as LogNormalSI
from .baselines import NearestEarlier as NearestEarlier
from .baselines import Random as Random
from .baselines import TemPrior as TemPrior
from .baselines import fit_all as fit_all
from .metrics import Result as Result
from .metrics import evaluate as evaluate
from .metrics import hit_rate as hit_rate
from .metrics import reciprocal_rank as reciprocal_rank
from .tasks import Task as Task
from .tasks import diseases as diseases
from .tasks import leave_one_disease_out as leave_one_disease_out
from .tasks import load_tasks as load_tasks

__version__ = "0.1.0"
