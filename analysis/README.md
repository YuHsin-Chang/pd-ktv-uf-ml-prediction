# Model development code

The code used to develop and evaluate the Kt/V and ultrafiltration models for
CAPD and APD reported in the manuscript (the web tool in `app/` uses the CAPD
models only). The patient data cannot be shared (ethics committee restriction). The expected input table and its columns are described at the top
of `data.py`; a synthetic sample in the same format can be generated to run the code.

`article_final.py` is the main script. It

1. splits patients into a training set (70 %) and a held-out test set (30 %),
   so that all records of a patient are in only one of the two sets;
2. compares candidate algorithms by patient-grouped 5-fold cross-validation,
   with monotone constraints so that a larger dialysate volume or a higher
   glucose concentration never lowers the predicted Kt/V;
3. refits the selected model on the whole training set and evaluates it once on
   the test set (bootstrap confidence intervals by patient);
4. fits the ultrafiltration quantile models (10th, 50th and 90th percentiles);
5. does this for models without and with data from a previous prescription.

`calibration_slope.py` computes the calibration slope of the final Kt/V models
(observed regressed on predicted, with patient-level bootstrap 95% CIs).
`arep_comparison.py` compares the model with the published formulas of the AREP PD
Calculator (implemented in `arep_formula.py`) on the same test records.
`export_model_metrics.py` writes the performance summary shown in the web tool.
The other files are modules used by these scripts.

## Running the code on synthetic sample data

`make_sample_data.py` writes `data/sample_records.csv`, about 330 **synthetic**
records generated from fixed ranges and simple made-up formulas. No patient data
were used to create them. They only show that the pipeline runs; **the results are
meaningless and unrelated to the manuscript.** Run from the repository root:

```bash
pip install numpy==1.26.4 pandas==2.3.3 scikit-learn==1.7.2 catboost==1.2.10 xgboost==3.1.3 lightgbm==4.6.0 shap==0.48.0 scipy==1.15.2 joblib==1.5.3
python analysis/make_sample_data.py
python analysis/article_final.py        --data data/sample_records.csv   # about 4 minutes
python analysis/calibration_slope.py    --data data/sample_records.csv
python analysis/arep_comparison.py      --data data/sample_records.csv
python analysis/export_model_metrics.py --data data/sample_records.csv
```

Outputs are written to `model/article_final/` and `log/` in the repository root.
These models are trained on synthetic data; the web tool always uses the models in
`app/backend/model/`, which are not affected.

Tested with Python 3.10, numpy 1.26.4, pandas 2.3.3, scikit-learn 1.7.2, CatBoost 1.2.10,
XGBoost 3.1.3, LightGBM 4.6.0, SHAP 0.48.0 and SciPy 1.15.2.
