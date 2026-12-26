"""The benchmark's unit of work: rank the candidate infectors of one case."""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

__all__ = ["Task", "diseases", "leave_one_disease_out", "load_tasks"]


@dataclass(frozen=True)
class Task:
    """One ranking question.

    Attributes:
        tree: Identifier of the outbreak, e.g. ``"cog.2005.ebv.1.00"``.
        disease: Disease of the outbreak, e.g. ``"Ebola"``.
        case: Identifier of the infectee, unique within the tree.
        true_infector: The case that actually infected it, as recorded in the
            source tree. This is the answer.
        candidates: Every other case of the outbreak with a known onset day,
            in a fixed order.
        onset: Onset day of the infectee.
        candidate_onsets: Onset day of each candidate, aligned with
            ``candidates``.

    A day is a count of days on an arbitrary origin, so only differences
    between days of one outbreak mean anything.
    """

    tree: str
    disease: str
    case: str
    true_infector: str
    candidates: tuple[str, ...]
    onset: float
    candidate_onsets: np.ndarray

    @property
    def gaps(self) -> np.ndarray:
        """Days from each candidate's onset to the infectee's own.

        Positive means the candidate fell ill first, which is the usual
        direction of transmission.

        Examples:
            >>> t = load_tasks()[0]
            >>> bool(t.gaps[t.answer_index] > 0)
            True
        """
        return self.onset - self.candidate_onsets

    @property
    def answer_index(self) -> int:
        """Position of the true infector in ``candidates``.

        Examples:
            >>> t = load_tasks()[0]
            >>> t.candidates[t.answer_index] == t.true_infector
            True
        """
        return self.candidates.index(self.true_infector)


def _data_file(name: str) -> Path:
    return Path(str(resources.files("infectorbench") / "data" / name))


def load_tasks(path: str | Path | None = None) -> list[Task]:
    """Loads every task of the benchmark.

    Args:
        path: Directory holding ``cases.csv``. Defaults to the packaged data.

    Returns:
        list[Task]: The tasks, ordered by outbreak and then by case.

    Raises:
        FileNotFoundError: If ``cases.csv`` is not where ``path`` says.

    Examples:
        >>> tasks = load_tasks()
        >>> len(tasks) > 1000
        True
    """
    cases_path = Path(path) / "cases.csv" if path else _data_file("cases.csv")
    if not cases_path.is_file():
        raise FileNotFoundError(f"No cases.csv at {cases_path}")

    by_tree: dict[str, list[dict[str, str]]] = defaultdict(list)
    with open(cases_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            by_tree[row["tree"]].append(row)

    tasks: list[Task] = []
    for tree, rows in by_tree.items():
        rows.sort(key=lambda r: r["case"])
        onsets = {r["case"]: float(r["day"]) for r in rows}
        if len(onsets) < 3:
            # With one candidate the ranking is trivial.
            continue
        for row in rows:
            parent = row["parent"]
            if parent not in onsets or parent == row["case"]:
                continue
            others = [c for c in onsets if c != row["case"]]
            tasks.append(
                Task(
                    tree=tree,
                    disease=row["disease"],
                    case=row["case"],
                    true_infector=parent,
                    candidates=tuple(others),
                    onset=onsets[row["case"]],
                    candidate_onsets=np.array([onsets[c] for c in others], float),
                )
            )
    return tasks


def diseases(tasks: list[Task]) -> list[str]:
    """The diseases the tasks cover, in alphabetical order.

    Args:
        tasks: Tasks to summarize.

    Returns:
        list[str]: Sorted disease names.

    Examples:
        >>> len(diseases(load_tasks())) >= 10
        True
    """
    return sorted({t.disease for t in tasks})


def leave_one_disease_out(tasks: list[Task]):
    """Splits the tasks so that no disease is both trained on and tested on.

    A method trained on the gaps of one disease and tested on the same disease
    is measuring how well it fits that outbreak, not whether it transfers. Each
    fold holds out one disease.

    Args:
        tasks: Tasks to split.

    Yields:
        tuple[str, list[Task], list[Task]]: Held-out disease, training tasks,
        test tasks.

    Examples:
        >>> name, train, test = next(iter(leave_one_disease_out(load_tasks())))
        >>> all(t.disease != name for t in train)
        True
    """
    for name in diseases(tasks):
        train = [t for t in tasks if t.disease != name]
        test = [t for t in tasks if t.disease == name]
        yield name, train, test
