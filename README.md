# DS Lab 7 — Neural Networks

Implementation of [UNI-DS/DS-Lab-7](https://github.com/UNI-DS/DS-Lab-7), using the supplied UCI Wine Quality datasets (6,497 observations).

## Setup (Windows PowerShell)

Use Python 3.11, preferably a 64-bit installation. TensorFlow runs on CPU; a GPU is not required.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux/macOS, use `source venv/bin/activate`. TensorFlow installation requires sufficient disk space.

## Run the laboratory

```powershell
python src/tasks.py
```

The default is 50 epochs for each model, batch size 32 and a 20% internal validation split. For a quick demonstration:

```powershell
python src/tasks.py --epochs 5 --no-show
```

## Task 1: Preprocessing

Load both CSV datasets, add the type column, remove incomplete records, filter outliers using simultaneous 1.5-IQR bounds, encode type with LabelEncoder, and fit StandardScaler only on the outer training set. Both models exclude type and quality from their input features.

## Task 2: Regression

Predict numeric quality ratings using a Keras Sequential network with input dimension 11, Dense layers of 11, 64, 32 and 16 ReLU neurons and one linear output. Adam optimizer, mean squared error loss and MSE metric. Evaluate held-out MSE and R².

## Task 3: Classification

Map quality 0–5 to Low, 6–7 to Medium, and 8–10 to High. One-hot encode the three labels. The network uses the same hidden architecture with a three-neuron softmax output, Adam and categorical cross-entropy. Report accuracy and precision, recall and F1 by class. The demonstration uses a stratified 80/20 split for classification.

## Outputs

The script prints metrics and saves these generated plots:
- regression_history.png
- regression_predictions.png
- classification_history.png
- confusion_matrix.png

## Testing

```powershell
python -m pytest tests/ -v
```

The eight original unit tests are preserved. GitHub Actions runs the tests and a five-epoch demonstration.

## Methodological notes

The demonstration follows the original starter's order: IQR filtering precedes the outer train/test split. Therefore results describe the filtered population, and the IQR bounds are not independently estimated on training data. For strict prospective evaluation, estimate outlier thresholds and scaling on training data only; also split validation before fitting any learned preprocessing. Duplicate observations are retained to match the supplied data. Class imbalance means accuracy alone can be misleading; inspect the per-class report and majority-class baseline. Random seed 42 is used, but numerical results can vary across hardware and TensorFlow versions.
