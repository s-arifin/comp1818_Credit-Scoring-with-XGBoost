# Credit scoring with XGBoost and Dispersive Flies Optimisation

I built this project for COMP1818 Artificial Intelligence Applications. I use the German Credit dataset to compare grid search, random search and Dispersive Flies Optimisation (DFO) for tuning XGBoost. I also compare the tuned models with standard and trivial baselines, and use the dataset's 5:1 cost matrix to decide when to reject an application.

## Project files

| File | What I use it for |
| --- | --- |
| `credit_scoring_dfo.ipynb` | The full experiment, with outputs from the run reported in my coursework. |
| `build_notebook.py` | The source I use to rebuild the notebook. |
| `models/xgboost-dfo.joblib` | My fitted DFO-tuned XGBoost pipeline, including preprocessing and the decision threshold. The notebook's "Saving my trained model" cell writes this file and checks it. |
| `data/` | A copy of the input ARFF file and its source information. |
| `figures/` and `results/` | The figures as PDFs and the result tables as CSV and LaTeX. |

## Dataset

I use OpenML's `credit-g` dataset (version 1, ID 31). The notebook fetches this version automatically. If OpenML cannot be reached, it loads the identical ARFF copy in `data/` (downloading it from this repository when run in Colab).

- [OpenML credit-g](https://www.openml.org/d/31)
- Hans Hofmann (1994), [Statlog (German Credit Data)](https://doi.org/10.24432/C5NC77), UCI Machine Learning Repository, CC BY 4.0.

## Reproducing my results

I ran the notebook with Python 3.14.4 and the library versions in `requirements.txt`. The full run uses `QUICK = False`. I use `QUICK = True` for a shorter run with a smaller search budget and fewer seeds. The notebook writes figures and tables to `figures/` and `results/`, and the trained model to `models/`. The full run took about four minutes on my machine.

For a local run, I install the dependencies, then open the notebook and run all cells.

```bash
python -m pip install -r requirements.txt jupyter
jupyter notebook credit_scoring_dfo.ipynb
```

The notebook can also be opened in Google Colab using **File → Upload notebook**, followed by **Runtime → Run all**. I used seed 42 for the data split and folds, and seeds 0, 1 and 2 for the stochastic searches.

## My trained DFO model

I fitted this pipeline on the 800 training applicants and selected its threshold of 0.19 using out-of-fold training scores. The pipeline expects a pandas DataFrame with the original 20 feature columns. For example, with `applicants` containing those columns:

```python
from joblib import load

model = load('models/xgboost-dfo.joblib')
p_bad = model['pipeline'].predict_proba(applicants)[:, 1]
rejected = p_bad >= model['threshold']
```

On the 200 held-out applicants, this pipeline scored 0.806 ROC-AUC and an average cost of 0.560 at its selected threshold. The random-search model had the lowest observed test cost, at 0.480 per applicant.

## References

- Lessmann et al. (2015), [Benchmarking state-of-the-art classification algorithms for credit scoring](https://doi.org/10.1016/j.ejor.2015.05.030).
- al-Rifaie (2014), [Dispersive Flies Optimisation](https://doi.org/10.15439/2014F142).
- Chen and Guestrin (2016), [XGBoost](https://doi.org/10.1145/2939672.2939785).
- Lundberg and Lee (2017), [A Unified Approach to Interpreting Model Predictions](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html).
