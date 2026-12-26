"""Scoring a ranking, with ties handled explicitly."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tasks import Task, load_tasks  # noqa: F401 - load_tasks is used in doctests

__all__ = ["Result", "evaluate", "hit_rate", "reciprocal_rank"]


def _rank_window(scores: np.ndarray, answer: int) -> tuple[int, int]:
    """Positions the true infector could take once ties are broken.

    Args:
        scores: Score of each candidate, higher meaning more likely.
        answer: Index of the true infector.

    Returns:
        tuple[int, int]: First and last possible rank, counting from 1.

    Examples:
        >>> _rank_window(np.array([1.0, 3.0, 3.0]), 1)
        (1, 2)
    """
    true = scores[answer]
    better = int((scores > true).sum())
    tied = int((scores == true).sum())
    return better + 1, better + tied


def reciprocal_rank(scores: np.ndarray, answer: int) -> float:
    """Reciprocal rank of the true infector, averaged over tied orders.

    A method that scores every candidate alike would otherwise look good or
    bad purely by the order the candidates happen to be in. This averages
    ``1 / rank`` over every order the tie allows, so such a method scores what
    guessing is worth and no more.

    Args:
        scores: Score of each candidate, higher meaning more likely.
        answer: Index of the true infector.

    Returns:
        float: Expected reciprocal rank, between 0 and 1.

    Examples:
        >>> reciprocal_rank(np.array([0.0, 0.0]), 0)
        0.75
        >>> reciprocal_rank(np.array([2.0, 1.0]), 0)
        1.0
    """
    first, last = _rank_window(scores, answer)
    return float(np.mean(1.0 / np.arange(first, last + 1)))


def hit_rate(scores: np.ndarray, answer: int, k: int) -> float:
    """Chance the true infector lands in the top ``k`` once ties are broken.

    Args:
        scores: Score of each candidate, higher meaning more likely.
        answer: Index of the true infector.
        k: Size of the top list.

    Returns:
        float: Between 0 and 1; a whole number unless the answer is tied.

    Examples:
        >>> hit_rate(np.array([0.0, 0.0, 0.0]), 0, k=1)
        0.3333333333333333
    """
    first, last = _rank_window(scores, answer)
    within = len([r for r in range(first, last + 1) if r <= k])
    return within / (last - first + 1)


@dataclass(frozen=True)
class Result:
    """What a method scored on a set of tasks.

    Attributes:
        mrr: Mean reciprocal rank.
        top1: Share of tasks whose top answer is the true infector.
        top5: Share whose top five hold it.
        n_tasks: Tasks scored.
        mrr_ci: 95% interval for ``mrr``, resampling outbreaks rather than
            tasks, because tasks from one outbreak are not independent.
    """

    mrr: float
    top1: float
    top5: float
    n_tasks: int
    mrr_ci: tuple[float, float]

    def __str__(self) -> str:
        """One line, for a table.

        Examples:
            >>> str(Result(0.5, 0.3, 0.8, 10, (0.4, 0.6)))
            'MRR 0.500 [0.400-0.600]  Top-1 0.300  Top-5 0.800  n=10'
        """
        return (
            f"MRR {self.mrr:.3f} [{self.mrr_ci[0]:.3f}-{self.mrr_ci[1]:.3f}]  "
            f"Top-1 {self.top1:.3f}  Top-5 {self.top5:.3f}  n={self.n_tasks}"
        )


def evaluate(scorer, tasks: list[Task], n_boot: int = 1000, seed: int = 0) -> Result:
    """Scores a method on the given tasks.

    Args:
        scorer: Callable taking a :class:`~infectorbench.tasks.Task` and
            returning one score per candidate, higher meaning more likely.
        tasks: Tasks to score.
        n_boot: Resamples for the confidence interval. 0 skips it.
        seed: Seed for the resampling.

    Returns:
        Result: The scores.

    Raises:
        ValueError: If ``tasks`` is empty, or a scorer returns the wrong
            number of scores.

    Examples:
        >>> from infectorbench.baselines import FixedGap
        >>> r = evaluate(FixedGap(20), load_tasks()[:50], n_boot=0)
        >>> 0 <= r.mrr <= 1
        True
    """
    if not tasks:
        raise ValueError("No tasks to evaluate.")
    rr, t1, t5, trees = [], [], [], []
    for task in tasks:
        scores = np.asarray(scorer(task), dtype=float)
        if scores.shape != (len(task.candidates),):
            raise ValueError(
                f"{scorer!r} returned {scores.shape} scores for "
                f"{len(task.candidates)} candidates of {task.tree}/{task.case}"
            )
        if not np.isfinite(scores).any():
            raise ValueError(f"{scorer!r} returned no finite score for {task.case}")
        scores = np.where(np.isfinite(scores), scores, -np.inf)
        answer = task.answer_index
        rr.append(reciprocal_rank(scores, answer))
        t1.append(hit_rate(scores, answer, 1))
        t5.append(hit_rate(scores, answer, 5))
        trees.append(task.tree)

    rr = np.array(rr)
    low, high = float("nan"), float("nan")
    if n_boot:
        # Resample outbreaks, not tasks: one outbreak's tasks share its cases.
        groups = {}
        for i, tree in enumerate(trees):
            groups.setdefault(tree, []).append(i)
        names = list(groups)
        rng = np.random.default_rng(seed)
        draws = [
            rr[
                np.concatenate(
                    [groups[names[j]] for j in rng.integers(0, len(names), len(names))]
                )
            ].mean()
            for _ in range(n_boot)
        ]
        low, high = (float(x) for x in np.percentile(draws, [2.5, 97.5]))
    return Result(
        float(rr.mean()),
        float(np.mean(t1)),
        float(np.mean(t5)),
        len(tasks),
        (low, high),
    )
