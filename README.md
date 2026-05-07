# Parkinson's Disease Prediction and Analysis

This project uses a machine learning pipeline to analyze a Parkinson's disease dataset and predict whether a person is healthy or has Parkinson's disease based on biomedical voice measurements.

The script:

- Loads and preprocesses the dataset
- Splits the data into training and testing sets
- Standardizes feature values
- Trains a linear Support Vector Machine (SVM) classifier
- Evaluates training and test accuracy
- Generates a multi-panel visualization summarizing the dataset and model performance

## Project Structure

```text
.
|-- Model.py
|-- parkinsoncleaned.csv
|-- parkinson_analysis.png
|-- .matplotlib/
`-- README.md
```

## Features

- Binary classification of Parkinson's disease status
- Data preprocessing with `StandardScaler`
- Model training using `sklearn.svm.SVC`
- Accuracy evaluation on both training and testing data
- Automatic chart generation for data exploration and model summary

## Dataset

The dataset file used in this project is:

`parkinsoncleaned.csv`

The script expects the dataset to contain:

- A `name` column for subject identification
- A `status` column as the target label
- Multiple numeric biomedical voice features such as:
  - `MDVP:Fo(Hz)`
  - `MDVP:Jitter(%)`
  - `MDVP:Shimmer`

Target meaning:

- `0` = Healthy
- `1` = Parkinson's disease

## Technologies Used

- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Installation

Make sure Python 3 is installed, then install the required packages:

```bash
pip install pandas matplotlib seaborn scikit-learn
```

## How to Run

Run the project with:

```bash
python Model.py
```

## What the Script Does

`Model.py` performs the following steps:

1. Reads the dataset from `parkinsoncleaned.csv`
2. Separates input features and target labels
3. Splits the dataset into training and testing sets using stratified sampling
4. Standardizes the feature values
5. Trains a linear SVM model
6. Calculates training and testing accuracy
7. Creates a combined analysis figure and saves it as `parkinson_analysis.png`

## Output

When the script runs successfully, it prints model performance in the terminal and saves a visualization image.

Example output:

```text
Training Accuracy: 1.0000
Test Accuracy: 1.0000
Saved analysis chart to: C:\Users\91831\Desktop\Project\parkinson_analysis.png
```

Generated file:

- `parkinson_analysis.png`

## Visualization Contents

The generated analysis image includes:

- Status distribution count plot
- Train vs test accuracy bar chart
- Feature correlation heatmap
- Distribution plots for selected features:
  - `MDVP:Fo(Hz)`
  - `MDVP:Jitter(%)`
  - `MDVP:Shimmer`

## Model Details

- Algorithm: Support Vector Machine
- Kernel: Linear
- Train-test split: 80% training, 20% testing
- Random state: `2`
- Scaling method: `StandardScaler`

## Notes

- The script sets a local Matplotlib configuration directory using `.matplotlib` so plots can be generated reliably inside the project folder.
- The Matplotlib backend is set to `Agg`, which allows the script to save plots without opening a GUI window.
- The current result shows perfect training and testing accuracy on this dataset split. In real-world machine learning work, this should be interpreted carefully and validated further.

## Possible Improvements

- Add a `requirements.txt` file
- Add confusion matrix and classification report
- Compare SVM with other classifiers
- Perform cross-validation
- Add feature importance or dimensionality reduction analysis
- Build a simple web app interface for predictions

## Author

Created as a machine learning project for Parkinson's disease analysis and prediction.
