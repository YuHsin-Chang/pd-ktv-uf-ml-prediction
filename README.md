# PD Kt/V and Ultrafiltration Prediction and CAPD Prescription Recommendation

Code, trained models and a web tool accompanying the manuscript:

> *Prediction of Peritoneal Kt/V and Ultrafiltration and Assisting Peritoneal Dialysis Prescription by Machine Learning* — I-Kuan Wang, Yu-Hsin Chang. [Journal], [Year]. DOI: [to be added]

China Medical University Hospital, Taiwan.

The study developed Kt/V and ultrafiltration (UF) prediction models for both
**CAPD and APD**. The prescription recommendation tool is enabled for **CAPD only**,
because the APD models had insufficient predictive performance.

> ⚠ **Research use only.** This software is not a medical device and has not been
> approved by any regulatory authority. It does not replace clinical judgement;
> every suggested prescription must be reviewed by a physician.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24710866.svg)](https://doi.org/10.5281/zenodo.24710866)

**Version:** 1.0.0  ·  **Online demo:** [Hugging Face Spaces](https://huggingface.co/spaces/yuhsintw/pd-ktv-uf-ml-prediction) (may take about a minute to start if it has not been used recently)

---

## Contents

| Folder | What it is |
|---|---|
| [`app/`](app) | The CAPD prescription recommendation tool (FastAPI back end + React front end) and the four CAPD models it uses |
| [`analysis/`](analysis) | Code used to develop and evaluate the CAPD and APD models in the manuscript, with a synthetic sample data generator so that it can be run (see [analysis/README.md](analysis/README.md)) |

The patient data used to train the models cannot be shared publicly because of
ethics committee (IRB) restrictions. Requests for data access should be addressed
to the corresponding author (see [Contact](#contact)). The synthetic sample data
contain no patient information and give results unrelated to the manuscript.

---

## What the recommendation tool does

Given a CAPD patient's characteristics (sex, age, height, weight, PET category,
residual renal Kt/V; optionally the previous prescription and its result) and a
target peritoneal Kt/V, the tool:

1. enumerates candidate CAPD prescriptions (glucose / icodextrin bag volumes and dwell times) that satisfy practical prescribing rules;
2. predicts the peritoneal Kt/V of each candidate (CatBoost with monotone constraints);
3. returns the prescriptions whose predicted Kt/V is closest to the target, each with a predicted daily ultrafiltration range (10th–90th percentile, quantile models);
4. for each prescription, shows "what-if" adjustments and a breakdown of the factors driving the prediction.

Two model sets are used automatically:

| Situation | Kt/V model | UF model |
|---|---|---|
| No previous prescription | `CAPD_ktv_without_prior.pkl` (CatBoost) | `CAPD_uf_without_prior.pkl` (CatBoost, q10/q50/q90) |
| Previous prescription available | `CAPD_ktv_with_prior.pkl` (CatBoost) | `CAPD_uf_with_prior.pkl` (Gradient boosting, q10/q50/q90) |

**Scope.** Adult CAPD patients, age 18–90 years, height 140–185 cm, weight
30–115 kg — the range of the training data, which came from a single centre in
Asia. APD is not supported (the APD models had insufficient predictive performance).

**Privacy.** The tool does not store anything. Inputs are used only to compute
the response and are not written to disk or logged. When using the online demo,
inputs are sent to the Hugging Face server; do not enter information that could
identify a patient.

---

## Installation and use

Two options. Both give exactly the same results as the online demo.

### Option A — Docker (recommended)

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows / macOS) or Docker Engine (Linux).

```bash
git clone https://github.com/YuHsin-Chang/pd-ktv-uf-ml-prediction.git
cd pd-ktv-uf-ml-prediction
docker compose up
```

The first run builds the image (a few minutes). When the log shows
`Uvicorn running on http://0.0.0.0:8000`, open **http://localhost:8000** in a browser.

Stop with `Ctrl+C` (or `docker compose down`).

### Option B — Python

Requires Python 3.10 (other 3.10+ versions are likely to work but were not tested).
Node.js is **not** needed: the built web page is included in `app/frontend/dist`.

```bash
git clone https://github.com/YuHsin-Chang/pd-ktv-uf-ml-prediction.git
cd pd-ktv-uf-ml-prediction/app/backend

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
```

Open **http://localhost:8000** in a browser. Stop with `Ctrl+C`.

> The package versions in `requirements.txt` are pinned to those used to train
> the models (notably scikit-learn 1.7.2 and CatBoost 1.2.10). Other versions may
> fail to load the model files.

### Using the web page

1. **Patient** (left panel): sex, age, height, weight, PET category, residual renal Kt/V. Total body water is estimated with the Watson formula.
2. **Previous prescription** (optional): switch on if the patient has a previous prescription with a measured Kt/V; the "with prior" models are then used.
3. **Target peritoneal Kt/V**: use the slider. Ranges where no feasible prescription is predicted are greyed out.
4. Click **Recommend**. Each row is one prescription with predicted Kt/V and UF range; click **Explain** to see what-if adjustments and the factor breakdown.
5. **Fixed / Random** (top right): *Fixed* gives identical results for identical inputs; *Random* explores different prescription combinations on each run.

The ⓘ / guide buttons in the page explain each field and the model performance.

### API

The back end is a REST API; interactive documentation is available at
http://localhost:8000/docs once the server is running. Main endpoints:
`POST /api/recommend`, `POST /api/feasible-range`, `POST /api/explain`, `GET /api/model-info`.

---

## Development

To modify the front end, install Node.js 20+, then:

```bash
cd app/frontend
npm ci
npm run dev        # http://127.0.0.1:5173, proxies /api to the back end on port 8000
npm run build      # rebuild app/frontend/dist after changes
```

---

## Citation

If you use this code or tool, please cite the manuscript above and the software archive:

> Wang I-K, Chang Y-H. PD Kt/V and Ultrafiltration Prediction and CAPD Prescription
> Recommendation (v1.0.0). Zenodo; 2026. https://doi.org/10.5281/zenodo.24710866

The DOI above refers to version 1.0.0. To cite the latest version, use the concept DOI
[10.5281/zenodo.24710865](https://doi.org/10.5281/zenodo.24710865).

## Contact

**Yu-Hsin Chang** — jaller251@gmail.com

China Medical University Hospital, Taiwan.
Questions and bug reports can also be filed as GitHub issues.

## License

Released under the Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
If you redistribute a modified version, state the changes you made, as required by the license.
