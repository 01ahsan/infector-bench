# Where the data comes from

`cases.csv` is derived from the OutbreakTrees database.

- Database: Taube JC, Miller PB, Drake JM. "An open-access database of
  infectious disease transmission trees to explore superspreader epidemiology."
  *PLOS Biology* 20(6): e3001685 (2022).
  <https://doi.org/10.1371/journal.pbio.3001685>
- Data deposit: <https://doi.org/10.5061/dryad.nk98sf7w7> (CC0 1.0, public domain)
- Source file: `Tree_Creation.Rmd` in <https://github.com/DrakeLab/taube-transmission-trees>,
  which holds every tree as YAML.

The deposit is CC0, so this derived table may be redistributed. Please cite
the paper above in any work that uses them.

Regenerate the tables with:

    python scripts/build_data.py --source path/to/Tree_Creation.Rmd

`scripts/build_data.py` records the SHA-256 of the source file it read in
`data/build_info.json`, so a rebuild can be checked against this one.
