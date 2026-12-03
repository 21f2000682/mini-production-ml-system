# Telco Customer Churn ML Project

This is my assignment project for building a small end-to-end ML system using IBM's `Telco-Customer-Churn.csv` dataset. I split the work into four phases (data prep, training/evaluation, serving, and monitoring/benchmarking) along with a notebook for inference tests.

## Folder Structure

```text
mini-production-ml-system/
├── data/
│   ├── Telco-Customer-Churn.csv
│   └── processed/
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
├── artifacts/
│   ├── model_pipeline.joblib
│   ├── all_models.joblib
│   ├── evaluation_results.csv
│   ├── batch_predictions.csv
│   ├── drift_report.csv
│   └── benchmark_results.csv
├── src/
│   ├── data_pipeline.ipynb
│   ├── train.ipynb
│   └── evaluate.ipynb
├── serving/
│   ├── schemas.ipynb
│   ├── app.ipynb
│   └── predict_batch.ipynb
├── monitoring/
│   └── drift_monitor.ipynb
├── benchmarks/
│   └── benchmark.ipynb
├── tests/
│   └── test_inference.ipynb
├── requirements.txt
└── README.md
```

## Setup

Install the packages listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

> **Note:** The notebooks expect the raw dataset at `E:\mmlassignment\Telco-Customer-Churn.csv`. If you run this on another machine or folder, update `BASE_DIR` / `RAW_DATA_PATH` at the top of each notebook.

## How to Run

Open Jupyter Notebook and run the notebooks in order:

### Phase 1: Data Pipeline (`src/data_pipeline.ipynb`)
- Loads the raw CSV, drops `customerID`, fixes `TotalCharges` (some new customers with `tenure = 0` had blank spaces instead of numbers), and converts `Churn` to `0`/`1`.
- Saves stratified `train.csv`, `validation.csv`, and `test.csv` files.
- Leaves missing values un-imputed and features unscaled prior to splitting to prevent data leakage.

### Phase 2: Training and Evaluation (`src/train.ipynb`, `src/evaluate.ipynb`)
- **`train.ipynb`:** Combines the preprocessor and model in a `scikit-learn` `Pipeline` and compares a dummy baseline against Logistic Regression, Random Forest, and Gradient Boosting using 5-fold CV and `validation.csv`. Evaluates ROC-AUC, F1, recall, and precision, tests multiple probability thresholds, and saves the best model to `artifacts/model_pipeline.joblib`.
- **`evaluate.ipynb`:** Evaluates all saved models on the untouched `test.csv`, prints the classification report and confusion matrix, plots ROC curves, and saves the comparison table to `artifacts/evaluation_results.csv`.

### Phase 3: Serving (`serving/schemas.ipynb`, `serving/app.ipynb`, `serving/predict_batch.ipynb`)
- **`schemas.ipynb`:** Defines Pydantic classes (`CustomerInput`, `PredictionOutput`, `HealthResponse`) for validating the 19 customer features.
- **`app.ipynb`:** Sets up the `/health` and `/predict` FastAPI endpoints, tests them inside Jupyter using `TestClient`, and includes a final cell to launch Uvicorn and open `/docs`.
- **`predict_batch.ipynb`:** Runs predictions on a full CSV file at once and saves the output to `artifacts/batch_predictions.csv`.

### Phase 4: Monitoring and Benchmarking (`monitoring/drift_monitor.ipynb`, `benchmarks/benchmark.ipynb`)
- **`drift_monitor.ipynb`:** Compares incoming data against `train.csv` using KS tests for numeric columns and Chi-square tests for categorical columns. Since `test.csv` comes from the same split as `train.csv`, it also generates a simulated drifted batch to verify that alerts trigger. This checks feature and prediction drift only, as real concept drift requires actual future churn outcomes.
- **`benchmark.ipynb`:** Times single-row predictions and FastAPI `/predict` calls (Mean, P50, P95, P99 in ms) and measures batch throughput in rows per second.

### Tests (`tests/test_inference.ipynb`)
- Runs 7 quick checks to verify that predictions stay within bounds (`0`/`1` and `0.0` to `1.0`), repeated calls return the same result, missing values and unseen categories do not crash the pipeline, and invalid API requests are rejected with `422`.
