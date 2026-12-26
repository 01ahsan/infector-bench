"""Tests of the ranking metrics, on hand-made scores."""

import numpy as np
import pytest

from infectorbench.metrics import Result, evaluate, hit_rate, reciprocal_rank
from infectorbench.tasks import Task


def task(onsets, answer=0, tree="t", disease="D"):
    names = tuple(f"c{i}" for i in range(len(onsets)))
    return Task(
        tree=tree,
        disease=disease,
        case="x",
        true_infector=names[answer],
        candidates=names,
        onset=0.0,
        candidate_onsets=np.array(onsets, float),
    )


class TestReciprocalRank:
    def test_first_place_scores_one(self):
        assert reciprocal_rank(np.array([3.0, 1.0, 0.0]), 0) == 1.0

    def test_last_place(self):
        assert reciprocal_rank(np.array([0.0, 1.0, 3.0]), 0) == pytest.approx(1 / 3)

    def test_a_full_tie_scores_what_guessing_is_worth(self):
        # Three tied candidates: mean of 1, 1/2, 1/3.
        assert reciprocal_rank(np.zeros(3), 0) == pytest.approx(
            np.mean([1, 1 / 2, 1 / 3])
        )

    def test_partial_tie_averages_over_the_window(self):
        # One candidate is better, two are tied for second.
        assert reciprocal_rank(np.array([1.0, 2.0, 1.0]), 0) == pytest.approx(
            np.mean([1 / 2, 1 / 3])
        )

    def test_infinite_scores_rank_last(self):
        assert reciprocal_rank(np.array([-np.inf, 1.0]), 0) == pytest.approx(1 / 2)


class TestHitRate:
    def test_counts_only_the_top_k(self):
        scores = np.array([5.0, 4.0, 3.0, 2.0])
        assert hit_rate(scores, 0, 1) == 1.0
        assert hit_rate(scores, 3, 1) == 0.0
        assert hit_rate(scores, 3, 5) == 1.0

    def test_a_tie_gives_a_fraction(self):
        assert hit_rate(np.zeros(4), 0, 2) == 0.5


class TestEvaluate:
    def test_scores_a_perfect_and_a_hopeless_method(self):
        tasks = [task([1.0, 2.0, 3.0], answer=i) for i in range(3)]
        perfect = evaluate(
            lambda t: (
                -np.arange(len(t.candidates)) * 0.0
                + (np.arange(len(t.candidates)) == t.answer_index)
            ),
            tasks,
            n_boot=0,
        )
        assert perfect.mrr == 1.0 and perfect.top1 == 1.0 and perfect.n_tasks == 3
        guess = evaluate(lambda t: np.zeros(len(t.candidates)), tasks, n_boot=0)
        assert guess.mrr == pytest.approx(np.mean([1, 1 / 2, 1 / 3]))

    def test_bootstrap_interval_brackets_the_estimate(self):
        tasks = [task([1.0, 2.0, 3.0], answer=i % 3, tree=f"t{i}") for i in range(20)]
        result = evaluate(lambda t: t.candidate_onsets, tasks, n_boot=200, seed=1)
        assert result.mrr_ci[0] <= result.mrr <= result.mrr_ci[1]

    def test_wrong_number_of_scores_is_an_error(self):
        with pytest.raises(ValueError, match="scores"):
            evaluate(lambda t: np.zeros(99), [task([1.0, 2.0])], n_boot=0)

    def test_no_tasks_is_an_error(self):
        with pytest.raises(ValueError, match="No tasks"):
            evaluate(lambda t: np.zeros(2), [], n_boot=0)

    def test_result_formats_one_line(self):
        assert str(Result(0.5, 0.25, 0.75, 7, (0.4, 0.6))).startswith("MRR 0.500")
