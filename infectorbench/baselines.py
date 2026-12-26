"""Reference methods, from guessing to a fitted serial-interval model."""

from __future__ import annotations

import numpy as np

from .tasks import Task

__all__ = [
    "BASELINES",
    "FixedGap",
    "GaussianSI",
    "LogNormalSI",
    "NearestEarlier",
    "Random",
    "TemPrior",
    "fit_all",
]


class Random:
    """Scores every candidate alike, so the answer is a guess.

    This is the floor. Because :func:`~infectorbench.metrics.reciprocal_rank`
    averages over tied orders, this scores what guessing is worth on each
    outbreak, which depends on how many candidates it has.

    Examples:
        >>> from infectorbench.tasks import load_tasks
        >>> float(Random()(load_tasks()[0]).std())
        0.0
    """

    name = "random"

    def __call__(self, task: Task) -> np.ndarray:
        return np.zeros(len(task.candidates))


class FixedGap:
    """Prefers candidates whose onset is a fixed number of days earlier.

    This is the rule of thumb a field team applies without any fitting: the
    infector fell ill about one serial interval ago.

    Args:
        days: The expected gap, in days.

    Examples:
        >>> from infectorbench.tasks import load_tasks
        >>> float(FixedGap(10)(load_tasks()[0]).max()) <= 0
        True
    """

    def __init__(self, days: float = 20.0) -> None:
        self.days = float(days)
        self.name = f"fixed {days:g}-day gap"

    def __call__(self, task: Task) -> np.ndarray:
        return -np.abs(task.gaps - self.days)


class NearestEarlier:
    """Prefers the most recent candidate who fell ill before the case.

    Candidates who fell ill later are ranked last, in order of how much later.

    Examples:
        >>> from infectorbench.tasks import load_tasks
        >>> NearestEarlier().name
        'nearest earlier onset'
    """

    name = "nearest earlier onset"

    def __call__(self, task: Task) -> np.ndarray:
        gaps = task.gaps
        return np.where(gaps > 0, -gaps, -1e9 - np.abs(gaps))


class GaussianSI:
    """A normal serial interval fitted to known infector-infectee pairs.

    Args:
        mean: Mean gap in days.
        sd: Standard deviation in days.

    Examples:
        >>> GaussianSI(10, 5).name
        'Gaussian serial interval'
    """

    name = "Gaussian serial interval"

    def __init__(self, mean: float, sd: float) -> None:
        self.mean, self.sd = float(mean), max(float(sd), 1e-6)

    @classmethod
    def fit(cls, tasks: list[Task]) -> GaussianSI:
        """Fits the mean and spread to the true gaps of ``tasks``.

        Args:
            tasks: Tasks whose true infector is known.

        Returns:
            GaussianSI: The fitted model.

        Examples:
            >>> from infectorbench.tasks import load_tasks
            >>> GaussianSI.fit(load_tasks()).mean > 0
            True
        """
        gaps = np.array([t.gaps[t.answer_index] for t in tasks], float)
        return cls(gaps.mean(), gaps.std(ddof=1))

    def __call__(self, task: Task) -> np.ndarray:
        return -0.5 * ((task.gaps - self.mean) / self.sd) ** 2


class LogNormalSI:
    """A log-normal serial interval, which cannot run backwards in time.

    Serial intervals are skewed and rarely negative, so this fits the logarithm
    of the positive gaps. Candidates whose onset is not earlier score last.

    Args:
        mu: Mean of the logarithm of the gap.
        sigma: Standard deviation of the logarithm.

    Examples:
        >>> LogNormalSI(2.0, 0.6).name
        'log-normal serial interval'
    """

    name = "log-normal serial interval"

    def __init__(self, mu: float, sigma: float) -> None:
        self.mu, self.sigma = float(mu), max(float(sigma), 1e-6)

    @classmethod
    def fit(cls, tasks: list[Task]) -> LogNormalSI:
        """Fits to the positive true gaps of ``tasks``.

        Args:
            tasks: Tasks whose true infector is known.

        Returns:
            LogNormalSI: The fitted model.

        Raises:
            ValueError: If no task has a positive gap.

        Examples:
            >>> from infectorbench.tasks import load_tasks
            >>> LogNormalSI.fit(load_tasks()).sigma > 0
            True
        """
        gaps = np.array([t.gaps[t.answer_index] for t in tasks], float)
        gaps = gaps[gaps > 0]
        if gaps.size == 0:
            raise ValueError("No positive gaps to fit a log-normal to.")
        logs = np.log(gaps)
        return cls(logs.mean(), logs.std(ddof=1) if logs.size > 1 else 1.0)

    def __call__(self, task: Task) -> np.ndarray:
        gaps = task.gaps
        ok = gaps > 0
        logs = np.log(gaps[ok])
        out = np.empty(gaps.shape)
        out[ok] = -np.log(gaps[ok]) - 0.5 * ((logs - self.mu) / self.sigma) ** 2
        # A candidate who fell ill later cannot have infected this case under
        # this model. Rank those last, least impossible first, and keep the
        # scores finite so that a task with no earlier candidate still scores.
        floor = out[ok].min() if ok.any() else 0.0
        out[~ok] = floor - 1e6 + gaps[~ok]
        return out


class TemPrior:
    """The learned temporal prior of the ``temprior`` package, if installed.

    Install it with ``pip install temprior``. The package is a separate
    research tool; this wrapper only asks it to score a gap.

    Raises:
        ImportError: If ``temprior`` is not installed.

    Examples:
        >>> TemPrior.available() in (True, False)
        True
    """

    name = "learned temporal prior (temprior)"

    def __init__(self) -> None:
        from temprior import default_prior

        self._prior = default_prior()

    @staticmethod
    def available() -> bool:
        """Whether the optional ``temprior`` package can be imported.

        Returns:
            bool: True if it is installed.

        Examples:
            >>> isinstance(TemPrior.available(), bool)
            True
        """
        try:
            import temprior  # noqa: F401
        except Exception:
            return False
        return True

    def __call__(self, task: Task) -> np.ndarray:
        return np.asarray(self._prior.score(task.gaps), dtype=float)


def fit_all(train: list[Task]) -> list:
    """Builds every baseline, fitting those that need training data.

    Args:
        train: Tasks the fitted baselines may learn from.

    Returns:
        list: Baseline instances, each callable on a task.

    Examples:
        >>> from infectorbench.tasks import load_tasks
        >>> [b.name for b in fit_all(load_tasks())][:2]
        ['random', 'nearest earlier onset']
    """
    out = [
        Random(),
        NearestEarlier(),
        FixedGap(20.0),
        GaussianSI.fit(train),
        LogNormalSI.fit(train),
    ]
    if TemPrior.available():
        out.append(TemPrior())
    return out


BASELINES = (
    "random",
    "nearest earlier onset",
    "fixed 20-day gap",
    "Gaussian serial interval",
    "log-normal serial interval",
    "learned temporal prior (temprior)",
)
