"""Tests of the task loader and the baselines, against the packaged data."""

import numpy as np
import pytest

from infectorbench import baselines as bl
from infectorbench.metrics import evaluate
from infectorbench.tasks import Task, diseases, leave_one_disease_out, load_tasks


@pytest.fixture(scope="module")
def tasks():
    return load_tasks()


def synthetic(gaps, answer=0):
    names = tuple(f"c{i}" for i in range(len(gaps)))
    return Task(
        tree="t",
        disease="D",
        case="x",
        true_infector=names[answer],
        candidates=names,
        onset=100.0,
        candidate_onsets=np.array([100.0 - g for g in gaps], float),
    )


class TestLoader:
    def test_the_benchmark_has_the_expected_shape(self, tasks):
        assert len(tasks) > 1000
        assert len({t.tree for t in tasks}) > 50
        assert len(diseases(tasks)) >= 10

    def test_every_task_is_well_formed(self, tasks):
        for t in tasks:
            assert t.true_infector in t.candidates
            assert t.case not in t.candidates
            assert len(t.candidates) == len(t.candidate_onsets) >= 2
            assert np.isfinite(t.candidate_onsets).all()

    def test_candidates_are_unique_within_a_task(self, tasks):
        for t in tasks[:200]:
            assert len(set(t.candidates)) == len(t.candidates)

    def test_most_true_gaps_run_forwards_and_are_plausible(self, tasks):
        gaps = np.array([t.gaps[t.answer_index] for t in tasks])
        # Same-day onsets are common and legitimate; onsets running backwards
        # are not, and should stay rare.
        assert (gaps >= 0).mean() > 0.97
        assert (gaps < 0).mean() < 0.02
        assert np.median(gaps) < 30

    def test_some_questions_have_no_earlier_candidate(self, tasks):
        # These are the hard ones: a backwards-only method cannot win them.
        assert 0 < sum(1 for t in tasks if (t.gaps > 0).sum() == 0) < len(tasks) / 10

    def test_missing_data_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_tasks(tmp_path)


class TestSplit:
    def test_no_disease_appears_on_both_sides(self, tasks):
        folds = list(leave_one_disease_out(tasks))
        assert len(folds) == len(diseases(tasks))
        for name, train, test in folds:
            assert test and all(t.disease == name for t in test)
            assert all(t.disease != name for t in train)

    def test_every_task_is_tested_exactly_once(self, tasks):
        seen = sum(len(test) for _, _, test in leave_one_disease_out(tasks))
        assert seen == len(tasks)


class TestBaselines:
    def test_fixed_gap_prefers_its_own_gap(self):
        scores = bl.FixedGap(10)(synthetic([10, 3, 40]))
        assert int(np.argmax(scores)) == 0

    def test_nearest_earlier_ranks_later_cases_last(self):
        scores = bl.NearestEarlier()(synthetic([5, 30, -2]))
        assert int(np.argmax(scores)) == 0 and int(np.argmin(scores)) == 2

    def test_gaussian_fit_recovers_the_mean(self):
        model = bl.GaussianSI.fit([synthetic([8, 50]), synthetic([12, 50])])
        assert model.mean == pytest.approx(10.0)

    def test_lognormal_ranks_later_cases_last_but_finitely(self):
        scores = bl.LogNormalSI(2.0, 0.5)(synthetic([7, -3]))
        assert scores[1] < scores[0] and np.isfinite(scores).all()

    def test_lognormal_scores_a_task_with_no_earlier_candidate(self):
        scores = bl.LogNormalSI(2.0, 0.5)(synthetic([-1, -5]))
        assert np.isfinite(scores).all() and scores[0] > scores[1]
        with pytest.raises(ValueError, match="positive"):
            bl.LogNormalSI.fit([synthetic([-1, -2])])

    def test_random_ties_everything(self):
        assert len(set(bl.Random()(synthetic([1, 2, 3])))) == 1

    def test_every_baseline_beats_guessing_on_the_real_data(self, tasks):
        sample = tasks[:300]
        floor = evaluate(bl.Random(), sample, n_boot=0).mrr
        for model in [
            bl.NearestEarlier(),
            bl.FixedGap(20),
            bl.GaussianSI.fit(tasks),
            bl.LogNormalSI.fit(tasks),
        ]:
            assert evaluate(model, sample, n_boot=0).mrr > floor, model.name

    def test_fit_all_includes_temprior_only_when_installed(self, tasks):
        names = [m.name for m in bl.fit_all(tasks[:100])]
        assert ("learned temporal prior (temprior)" in names) is bl.TemPrior.available()
