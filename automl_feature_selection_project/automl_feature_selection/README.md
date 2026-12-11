# AutoML – Feature Selection

A focused, runnable project bundle reconstructed from the AutoML-FE source modules shared in the conversation. It supports uploading tabular CSV datasets, selecting a target column, running one of four feature-selection families, comparing methods, and downloading results.

## What is included

- **Filter selection**: statistical scores such as mutual information and F-statistics.
- **Embedded selection**: model-based feature selection such as Random Forest and Lasso.
- **mRMR**: selects relevant features while penalizing redundancy.
- **Wrapper selection**: evaluates feature subsets using a predictive estimator; generally slower.
- **Auto selection**: compares filter, embedded, and mRMR candidates using cross-validation, then fits the chosen method on the full dataset.
- **Method comparison**: evaluates selectors with cross-validation and reports scores, runtime, stability, and feature overlap.
- **Streamlit UI**: upload a CSV, choose the target column, run selection, and download selected feature names / comparison tables.

## Setup (Windows PowerShell)

Open PowerShell in this folder and run:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, run the project using `\.venv\Scripts\python.exe -m streamlit run app.py` after installing dependencies into `.venv`.

## Use the app

1. Upload a `.csv` file, enter a local CSV file path (recommended for large files), or select a built-in sample dataset.

### Large datasets

The Streamlit browser upload limit is configured to **1 GB** in `.streamlit/config.toml`. This is only an upload ceiling, not a guarantee that your laptop can process a dataset of that size. For files larger than 200 MB, or whenever browser upload is slow, choose **Use CSV file path (large files)** and paste the full path, for example `C:\Users\YourName\Downloads\dataset.csv`. This reads the file directly from your laptop and bypasses browser upload limits.

Feature-selection algorithms still need to load data into memory. On a laptop with 8 GB RAM, a CSV file can require several times its on-disk size once loaded and transformed. Wrapper selection and method comparison can also be slow on wide datasets. Start with Auto-select or a single method, and try a smaller sample if memory or runtime becomes a problem.
2. Choose the target column you want to predict.
3. Choose **Auto-select best method**, **Compare methods**, or **Use one method**.
4. Choose the feature count and click **Run feature selection**.
5. Review the selected feature names, feature scores, evaluation summary, and download the CSV results.
6. To analyze another dataset, upload the next CSV and repeat.

## Important notes

- The target is removed from the input features and rows with a missing target are excluded.
- Feature selection and preprocessing in the comparison path are fitted inside each CV training fold, reducing leakage in the reported validation scores.
- The final selected feature list is then fitted on the full uploaded dataset. This is expected for producing a reusable final feature list; it is not the same as an unbiased final model score.
- Automatic selection currently compares filter, embedded, and mRMR methods. Wrapper selection is available in manual and comparison modes because it can be computationally expensive.
- For a reliable project report, describe CV results as estimates and state the dataset, target, task type, CV folds, random seed, and scoring metric.
- This is a feature-selection workflow, not a full AutoML model search or deployment system.
