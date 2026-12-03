Telco Customer Churn ML Project

This is my assignment project for building a small end-to-end ML system using IBM's Telco-Customer-Churn.csv dataset. I split the work into four phases (data prep, training/evaluation, serving, and monitoring/benchmarking) along with a notebook for inference tests.

Folder Structure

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


Setup

Install the packages listed in requirements.txt:

pip install -r requirements.txt


My notebooks expect the raw dataset at E:\mmlassignment\Telco-Customer-Churn.csv. If you run this on another machine or folder, just change BASE_DIR / RAW_DATA_PATH at the top of each notebook.

How to Run

Open Jupyter Notebook and run the notebooks in order:

Phase 1: Data Pipeline (src/data_pipeline.ipynb)
I load the raw CSV, drop customerID, fix TotalCharges (some new customers with tenure = 0 had blank spaces instead of numbers), turn Churn into 0/1, and save stratified train.csv, validation.csv, and test.csv files. I don't fill missing values or scale anything before splitting so there's no data leakage.

Phase 2: Training and Evaluation (src/train.ipynb, src/evaluate.ipynb)

In train.ipynb, I put the preprocessor and model together in a scikit-learn Pipeline and compare a dummy baseline against Logistic Regression, Random Forest, and Gradient Boosting using 5-fold CV and validation.csv. I check ROC-AUC, F1, recall, and precision, test a few probability thresholds, and save the best model to artifacts/model_pipeline.joblib.

In evaluate.ipynb, I test all saved models on the untouched test.csv, print the classification report and confusion matrix, plot ROC curves, and save the comparison table to artifacts/evaluation_results.csv.

Phase 3: Serving (serving/schemas.ipynb, serving/app.ipynb, serving/predict_batch.ipynb)

schemas.ipynb has my Pydantic classes (CustomerInput, PredictionOutput, HealthResponse) for validating the 19 customer features.

app.ipynb sets up the /health and /predict FastAPI endpoints, tests them inside Jupyter using TestClient, and has a cell at the end if I want to run Uvicorn and open /docs.

predict_batch.ipynb runs predictions on a full CSV file at once and saves the output to artifacts/batch_predictions.csv.

Phase 4: Monitoring and Benchmarking (monitoring/drift_monitor.ipynb, benchmarks/benchmark.ipynb)

In drift_monitor.ipynb, I compare incoming data against train.csv using KS tests for numeric columns and Chi-square tests for categorical columns. Since test.csv comes from the same split as train.csv, I also made a simulated drifted batch to verify that my alerts actually trigger. This only checks feature and prediction drift since real concept drift would need actual future churn outcomes.

In benchmark.ipynb, I time single-row predictions and FastAPI /predict calls (Mean, P50, P95, P99 in ms) and measure batch throughput in rows per second.

Tests (tests/test_inference.ipynb)
I run 7 quick checks to make sure predictions stay in bounds (0/1 and 0.0 to 1.0), repeated calls give the same result, missing values and unseen categories don't crash the pipeline, and bad API requests get rejected with 422.