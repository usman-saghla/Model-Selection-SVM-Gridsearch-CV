# Model Selection Examples: k-Fold Cross Validation & Grid Search

This repository contains two Jupyter notebooks that demonstrate model evaluation and hyperparameter tuning using scikit-learn on a small classification dataset (`Social_Network_Ads.csv`):

- `k_fold_cross_validation.ipynb` — shows training a Kernel SVM, computing a confusion matrix and accuracy, then applying k-Fold cross validation to estimate mean accuracy and standard deviation.
- `grid_search.ipynb` — trains a Kernel SVM and uses Grid Search (GridSearchCV) to find the best hyperparameters (C, kernel, gamma), then visualises decision boundaries for the training and test sets.

## Files in this repository

- `k_fold_cross_validation.ipynb` — kernel SVM, k-Fold CV, visualization of train/test decision boundaries.
- `grid_search.ipynb` — grid search over SVM parameters, cross-validation scoring, visualizations.
- `Social_Network_Ads.csv` — example dataset used by both notebooks.

## Summary of what each notebook does

1. Common preprocessing steps
   - Load `Social_Network_Ads.csv` with pandas.
   - Select features (`X`) and target (`y`).
   - Split into training and test sets (test_size=0.25, random_state=0).
   - Feature scale input features using `StandardScaler`.

2. `k_fold_cross_validation.ipynb`
   - Train an SVC with RBF kernel on the training data.
   - Predict on the test set and print a confusion matrix and accuracy score.
   - Apply `cross_val_score` (cv=10) to estimate mean accuracy and standard deviation.
   - Plot decision boundaries for training and test sets.

3. `grid_search.ipynb`
   - Define a parameter grid for SVC: linear kernel with several C values, and rbf kernel with C and gamma ranges.
   - Run `GridSearchCV` with `scoring='accuracy'` and `cv=10`, using `n_jobs=-1` to parallelize.
   - Print best accuracy and best parameters.
   - Visualize decision regions for training and test sets using a consistent color map and clean markers.

## Requirements

- Python 3.8+ (3.9/3.10 recommended).
- Jupyter / JupyterLab / VS Code with the Jupyter extension to open and run the notebooks.
- Common Python packages used by the notebooks:

- scikit-learn
- pandas
- numpy
- matplotlib

You can install the required packages into your environment (PowerShell example):

```powershell
# create and activate a virtual environment (optional)
python -m venv .venv; .\.venv\Scripts\Activate.ps1

# install packages
pip install --upgrade pip
pip install numpy pandas matplotlib scikit-learn jupyter
```

## How to run

1. Open this folder in VS Code or start Jupyter in this directory:

```powershell
jupyter notebook
# or
jupyter lab
```

2. Open either `k_fold_cross_validation.ipynb` or `grid_search.ipynb`.
3. Run cells top-to-bottom. If you get errors about missing packages, install them with pip.

Notes:
- Both notebooks assume `Social_Network_Ads.csv` is in the same folder and use `random_state = 0` for reproducibility where applicable.
- Visualizations use 2 features (Age and Estimated Salary). If you change features or preprocessing, update the visualization grid ranges accordingly.

## Expected outputs & where to look

- Confusion matrix and an accuracy score printed in the cell after predicting on `X_test`.
- Mean cross-validated accuracy and standard deviation from `cross_val_score`.
- Grid search prints: `Best Accuracy` (cross-validated) and `Best Parameters`.
- Plots: decision boundary visualizations for both training and test sets. These are useful for intuition but not a substitute for cross-validated metrics.

## Small checklist for reproducible results

- Keep `random_state=0` in train/test splitting and when creating the classifier if you want exact same splits/results.
- Use the same scaler fit on training data to transform test data (already done in the notebooks).

## Suggested next steps / improvements

- Add a `requirements.txt` (or `environment.yml`) so others can reproduce the environment exactly.
- Export the best estimator from `GridSearchCV` and save to disk with `joblib.dump` for reuse.
- Add a small `run.py` or `notebook-to-script` version to reproduce the printed metrics from the command line.
- Add more robust evaluation (precision, recall, ROC AUC) and reproducibility notes (seed, package versions).

## License & attribution

This repository mirrors educational examples from the "Machine Learning A-Z" tutorials and is intended for learning and demonstration. If you publish or share this on GitHub, please keep a short attribution in the `README` or repository description referencing the original course/content.