# infector-bench

Benchmark for "who infected whom". You get one case from an outbreak and have
to rank the other cases by how likely they are to be the one who infected it,
mostly from symptom onset dates.

- 1,231 questions, 80 outbreaks, 13 diseases (MERS, COVID-19, plague, measles, Ebola...)
- median 39 candidates per question
- answers come from published transmission trees

## Install

```bash
git clone https://github.com/01ahsan/infector-bench
cd infector-bench
pip install -e .
```

Not on PyPI yet. Use `pip install -e ".[test]"` if you want to run the tests.

## Usage

Write a function that gives one score per candidate, higher = more likely:

```python
from infectorbench import load_tasks, evaluate

tasks = load_tasks()

def my_method(task):
    # task.gaps = days from candidate onset to case onset
    return -abs(task.gaps - 12)

print(evaluate(my_method, tasks))
```

If your method needs training, use `leave_one_disease_out(tasks)`. It gives you
`(disease, train, test)`, so you never test on a disease you trained on.

Command line:

```bash
infectorbench summary
infectorbench leaderboard
```

The `temprior` row only shows up if you have it installed (`pip install temprior`).

## Results so far

Trained on 12 diseases, tested on the one left out.

| Method | MRR | 95% CI | Top-1 | Top-5 |
| --- | ---: | :---: | ---: | ---: |
| Fixed 20-day gap | 0.424 | 0.356 - 0.529 | 0.296 | 0.571 |
| Learned temporal prior (`temprior`) | 0.424 | 0.355 - 0.529 | 0.296 | 0.573 |
| Gaussian serial interval | 0.363 | 0.278 - 0.486 | 0.248 | 0.494 |
| Log-normal serial interval | 0.296 | 0.212 - 0.417 | 0.159 | 0.459 |
| Nearest earlier onset | 0.260 | 0.186 - 0.371 | 0.125 | 0.403 |
| Random | 0.165 | 0.119 - 0.241 | 0.061 | 0.247 |

The learned prior and a plain "20 days before" rule come out the same here. To
do much better you probably need more than onset dates.

## Notes

- MRR = mean reciprocal rank. Tied scores get averaged, so giving everyone the
  same score is just random.
- CIs resample outbreaks, not single questions.
- In 73 questions the infector got sick the same day as the case. In 68,
  nobody got sick earlier, so looking only at earlier cases can't get those.
- Outbreaks have 2 to 185 candidates.

## Data

From OutbreakTrees (CC0): Taube JC, Miller PB, Drake JM, PLOS Biology 2022,
https://doi.org/10.1371/journal.pbio.3001685. Please cite them if you use this.
More in [SOURCE.md](infectorbench/data/SOURCE.md). `scripts/build_data.py`
rebuilds the table.

## Adding a method

Add it to `infectorbench/baselines.py` and open a PR, or open an issue with your
numbers. Don't use the recorded infector of the case you are ranking.

## License

Code is MIT, data table is CC0.
