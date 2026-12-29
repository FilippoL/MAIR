# MAIR

Coursework for the Methods in AI Research course (2019): dialog act classification and a first restaurant-recommendation dialog system.

## Status

Old group coursework, not maintained. The dialog system handles only part of the conversation; several states are empty.

## Stack

Python with scikit-learn, NLTK, pandas, NumPy and `python-Levenshtein`. No requirements file.

## Contents

- `TextClassification/program.py` three classifiers (random baseline, keyword matching, random forest) with metrics and an interactive prompt
- `DialogSystem/program.py` text-based restaurant search using the classifier, with `ontology_dstc2.json` and `restaurantinfo.csv`
- `Report.pdf` evaluation of the classifiers

## Running it

`TextClassification/program.py` reads dialog logs from `../test/data/`, which is not in the repository (`test/` is git-ignored), so it does not run from a clean clone. The dialog system imports it as `TextClassification.program` and expects to be run from `DialogSystem/`. Unverified.

## Credits

Group work; the authors are listed in `Report.pdf`. No license is granted.
