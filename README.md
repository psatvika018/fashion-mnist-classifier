# Fashion-MNIST Image Classification

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/psatvika018/fashion-mnist-classifier/blob/main/Task2_Image_Classification.ipynb)

A TensorFlow/Keras project that trains and evaluates a convolutional neural network to classify grayscale clothing images from the Fashion-MNIST benchmark dataset.

## Project Overview

This project implements an end-to-end image classification pipeline:

- Loads the Fashion-MNIST dataset through Keras, with an OpenML fallback.
- Examines class balance and representative images.
- Normalizes image pixels and creates a reproducible train-validation-test split.
- Trains a convolutional neural network with regularization and callbacks.
- Evaluates the model with test accuracy, per-class precision, recall and F1-score.
- Produces a confusion matrix, training curves, sample predictions and reusable model artifacts.

The implementation is provided in `Task2_Image_Classification.ipynb`.

## Problem Statement

Fashion-MNIST contains 28 x 28 grayscale images that must be assigned to one of ten clothing categories. The challenge is to build a model that learns useful visual patterns and generalizes to unseen images across visually similar categories such as shirts, T-shirts, pullovers and coats.

This project treats the problem as a single-label multiclass image classification task.

## Dataset

The notebook uses Fashion-MNIST with the following characteristics:

| Attribute | Value |
|---|---:|
| Source | Zalando Research Fashion-MNIST |
| Images | 70,000 |
| Training images | 60,000 |
| Test images | 10,000 |
| Image dimensions | 28 x 28 pixels |
| Channels | 1, grayscale |
| Pixel range | 0 to 255 |
| Classes | 10 |

Classes:

1. T-shirt/top
2. Trouser
3. Pullover
4. Dress
5. Coat
6. Sandal
7. Shirt
8. Sneaker
9. Bag
10. Ankle boot

Dataset source: [Zalando Research Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)

## Technologies and Libraries

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- scikit-learn
- Jupyter Notebook

Dependencies are listed in `requirements.txt`.

## Data Preprocessing

The notebook applies the following preprocessing steps:

- Converts training and test pixel values from integer format to `float32`.
- Divides pixel values by 255 to scale them to the range 0 to 1.
- Adds a channel dimension, producing 28 x 28 x 1 tensors.
- Uses stratified sampling to create a validation split.
- Sets a fixed random seed for reproducible data and model behavior.

The configured data split is:

| Split | Images |
|---|---:|
| Training | 54,000 |
| Validation | 6,000 |
| Test | 10,000 |

## Model Architecture

The project uses a sequential convolutional neural network with two convolution blocks:

- Input: 28 x 28 x 1
- Block 1:
  - Two Conv2D layers with 32 filters and 3 x 3 kernels
  - Batch normalization after each convolution
  - ReLU activation
  - Max pooling
  - Dropout with a rate of 0.25
- Block 2:
  - Two Conv2D layers with 64 filters and 3 x 3 kernels
  - Batch normalization after each convolution
  - ReLU activation
  - Max pooling
  - Dropout with a rate of 0.25
- Flatten layer
- Dense layer with 128 units and ReLU activation
- Dropout with a rate of 0.40
- Dense output layer with 10 units and softmax activation

The model uses sparse categorical cross-entropy as the loss function and the Adam optimizer.

## Training Methodology

The notebook uses the following configuration:

| Setting | Value |
|---|---:|
| Random seed | 42 |
| Batch size | 128 |
| Maximum epochs | 20 |
| Learning rate | 0.001 |
| Early stopping patience | 3 epochs |
| Learning-rate reduction factor | 0.5 |
| Minimum learning rate | 0.00001 |

Training uses:

- Stratified train-validation split
- Validation loss monitoring
- Early stopping with restoration of the best validation weights
- Reduce-on-plateau learning-rate scheduling

## Evaluation Metrics

The notebook is designed to report:

- Test accuracy
- Macro and weighted F1-score
- Per-class precision
- Per-class recall
- Per-class F1-score
- Confusion matrix counts
- Row-normalized confusion matrix
- Top misclassification pairs
- Confidence on correct and incorrect predictions

Actual numerical results were not available in the workspace at README creation time. The following artifacts are generated when the save-output cell is completed:

- `artifacts/metrics.json`
- `artifacts/classification_report.csv`
- `artifacts/prediction_log_first50.csv`
- `artifacts/fashion_cnn.keras`

Run the complete notebook to populate those files and the remaining evaluation visualizations.

## Visualizations

The following visualizations are currently available in the repository:

### Class Distribution

![Fashion-MNIST class distribution](figures/01_class_distribution.png)

### Sample Images

![Sample image for each class](figures/02_sample_images.png)

### Pixel Normalization

![Pixel values before and after normalization](figures/03_normalization.png)

The notebook also generates:

- `04_training_curves.png`
- `05_per_class_metrics.png`
- `06_confusion_matrix.png`
- `07_sample_predictions.png`

## Project Folder Structure

```text
fashion-mnist-classifier/
├── Task2_Image_Classification.ipynb
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── figures/
│   ├── 01_class_distribution.png
│   ├── 02_sample_images.png
│   └── 03_normalization.png
└── artifacts/
    ├── fashion_cnn.keras
    ├── metrics.json
    ├── classification_report.csv
    └── prediction_log_first50.csv
```

The `artifacts/` folder is intended to store model outputs generated by the notebook.

## Installation

### Prerequisites

- Python 3.12 recommended
- pip
- Jupyter Notebook or JupyterLab

### Setup

```bash
git clone https://github.com/psatvika018/fashion-mnist-classifier.git
cd fashion-mnist-classifier
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run the Notebook

Start Jupyter:

```bash
jupyter notebook Task2_Image_Classification.ipynb
```

In Jupyter Notebook:

1. Select `Kernel`, then `Restart & Run All`.
2. Wait for data loading and model training to complete.
3. Review the generated charts and evaluation tables.
4. Confirm that files appear in `figures/` and `artifacts/`.

In Google Colab:

1. Open the notebook from the repository link in this README.
2. Optionally enable a GPU runtime for faster training.
3. Select `Runtime`, then `Run all`.

## Future Improvements

- Add data augmentation to improve robustness.
- Compare the CNN against transfer learning or more recent architectures.
- Tune learning rate, batch size, filters and dropout with cross-validation.
- Add calibration or confidence analysis.
- Export the model for a web or mobile inference application.
- Build an interactive inference interface.
- Add automated tests and a reproducible training script.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
