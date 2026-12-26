# infector-bench

**Who infected whom?** During an outbreak investigation, this question is
usually answered from the dates people fell ill. This is a public benchmark
for that task: given one case, rank everyone else in the same outbreak by how
likely they are to have infected it.

- **1,231 ranking questions** from **80 outbreaks** and **13 diseases**
  (COVID-19, MERS, Ebola, measles, smallpox, pneumonic plague and others)
- A median of **39 candidates** per question, so guessing scores badly
- Answers come from published, investigated transmission trees
- Built-in baselines, tie-aware metrics, and a split that never trains and
  tests on the same disease

## Install

```bash
git clone https://github.com/01ahsan/infector-bench
cd infector-bench
pip install -e .
```

A PyPI release will follow; until then install from source as above. The
optional `[test]` extra adds pytest.

## Use it

```python
from infectorbench import load_tasks, evaluate, leave_one_disease_out

tasks = load_tasks()
print(len(tasks), "questions")

def my_method(task):
    """One score per candidate; higher means more likely to be the infector."""
    return -abs(task.gaps - 12)      # task.gaps: days from candidate to case

print(evaluate(my_method, tasks))
```

To check that a method transfers to a disease it has never seen:

```python
for disease, train, test in leave_one_disease_out(tasks):
    model = fit_my_model(train)
    print(disease, evaluate(model, test))
```

From the command line:

```bash
infectorbench summary
infectorbench leaderboard --csv leaderboard.csv
```

## Where the baselines stand

Every method is fitted on the other twelve diseases and scored on the one held
out, so nothing here is fitted on the disease it is tested on.

| Method | MRR | 95% CI | Top-1 | Top-5 |
| --- | ---: | :---: | ---: | ---: |
| Fixed 20-day gap | 0.424 | 0.356 - 0.529 | 0.296 | 0.571 |
| Learned temporal prior (`temprior`) | 0.424 | 0.355 - 0.529 | 0.296 | 0.573 |
| Gaussian serial interval | 0.363 | 0.278 - 0.486 | 0.248 | 0.494 |
| Log-normal serial interval | 0.296 | 0.212 - 0.417 | 0.159 | 0.459 |
| Nearest earlier onset | 0.260 | 0.186 - 0.371 | 0.125 | 0.403 |
| Random | 0.165 | 0.119 - 0.241 | 0.061 | 0.247 |

Two things stand out. Timing alone gets a method roughly a quarter of the way
to the right answer and no further, and the learned prior lands exactly where a
single fixed 20-day gap lands. If a method is to beat this table, the evidence
is that it will have to use something other than the onset dates.

Reproduce the table with `infectorbench leaderboard --bootstrap`; the run
behind it is in [`results/leaderboard.csv`](results/leaderboard.csv).

## Scoring

The score is **mean reciprocal rank**: 1 if the true infector is ranked first,
1/2 if second, and so on. Ties are not broken arbitrarily. A method that gives
several candidates the same score gets the average of the ranks that tie
allows, so scoring everyone alike earns exactly what guessing is worth and no
more. `Top-1` and `Top-5` are reported the same way.

Confidence intervals resample **outbreaks**, not questions, because questions
from one outbreak share its cases and are not independent.

## What makes this hard

- Onsets are noisy, and 73 of the questions have an infector whose onset is
  the same day as the case. In 68, nobody in the outbreak fell ill earlier, so
  a method that only looks backwards in time cannot win them.
- Serial intervals differ by disease, so a model tuned on one disease is not
  guaranteed to transfer. The leave-one-disease-out split measures that
  directly.
- Outbreaks differ in size, from 2 to 185 candidates, so a method must not
  depend on a fixed number of candidates.

## Data

Derived from the **OutbreakTrees** database (Taube, Miller and Drake,
*PLOS Biology* 2022), which is public domain (CC0). Each case keeps its
outbreak, its recorded infector, its onset day, and age, sex and transmission
context where the source gave them. See
[`infectorbench/data/SOURCE.md`](infectorbench/data/SOURCE.md) and rebuild the
table with `scripts/build_data.py`.

Please cite the database in any work that uses this benchmark:

> Taube JC, Miller PB, Drake JM. An open-access database of infectious disease
> transmission trees to explore superspreader epidemiology. PLOS Biology 20(6):
> e3001685 (2022). https://doi.org/10.1371/journal.pbio.3001685

## Contributing a method

Open a pull request that adds your scorer to `infectorbench/baselines.py`, or
just open an issue with your leaderboard output. A method may use the onset
days, the outbreak's size, and any attribute in `cases.csv`; it must not use
the recorded infector of the case it is ranking.

## Licence

MIT for the code, CC0 for the derived data table.
