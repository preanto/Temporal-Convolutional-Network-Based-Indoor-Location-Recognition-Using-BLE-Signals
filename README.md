
# Temporal Convolutional Network–Based Indoor Location Recognition Using BLE Signals

This repository contains the implementation of a Temporal Convolutional Network (TCN)–based framework for indoor location recognition using Bluetooth Low Energy (BLE) RSSI signals, developed and evaluated on real-world data collected from a nursing care facility as part of the ABC 2026 Activity and Location Recognition Challenge (ALRC).

The project focuses on addressing key real-world challenges such as noisy BLE signals, beacon intermittency, irregular sampling, and severe class imbalance by leveraging temporal modeling and robust preprocessing strategies.

## Key Features

End-to-end BLE-based indoor localization pipeline

Robust RSSI preprocessing (aggregation, normalization, missing-value masking)

Temporal windowing for sequence modeling

Temporal Convolutional Network (TCN) with dilated causal convolutions

Explicit handling of class imbalance using Macro F1-score

Ablation study and baseline comparison (RF, SVM, MLP, k-NN, Logistic Regression)

Designed for real-world healthcare environments

## Dataset

Source: ABC 2026 Activity and Location Recognition Challenge

Environment: Real nursing care facility

Signals: BLE RSSI values from 25 fixed beacons

Time Resolution: 1-second aggregation

Classes: 22 indoor location labels (e.g., nurse station, kitchen, hallway, rooms)

## The dataset is not included in this repository due to licensing restrictions.
Please obtain it directly from the ABC Challenge organizers.

## Methodology Overview
1. BLE Signal Preprocessing

Filter BLE logs for a single mobile receiver

Aggregate RSSI values per second using maximum RSSI

Clip RSSI values to [-108, -22] dBm and normalize to [0, 1]

Encode missing signals with a sentinel value (-1)

Generate a binary presence mask for each beacon

Apply a 5-second rolling median filter

Final feature vector per timestep:

25 normalized RSSI values

25 beacon presence mask values

Total: 50 features

2. Temporal Window Construction

Sliding windows of 48 seconds

Stride of 2 seconds

Prediction corresponds to the final timestep of each window

3. Model Architecture (TCN)

Causal 1D dilated convolutions

Dilation factors: {1, 2, 4, 8}

Residual connections for stable training

Layer normalization + LeakyReLU

Dropout (0.30)

Final fully connected layer for 22-class classification

Total parameters: ~52K

4. Training Strategy

Loss: Class-weighted cross-entropy

Optimizer: AdamW

Learning rate: 3e-4

Batch size: 256

Gradient clipping: 1.0

Epochs: 80

Validation split: Stratified 80/20



The proposed TCN achieves the best Macro F1-score, indicating more balanced performance, especially for minority location classes.

## Repository Structure

├── Final_Location_classification_on_BLE_hospital_data_with_Ablation_Study.ipynb

├── README.md


Final_Location_classification_on_BLE_hospital_data_with_Ablation_Study.ipynb
Contains preprocessing, model training, evaluation, ablation study, and visualization.

How to Run
1. Environment Setup
pip install numpy pandas scikit-learn matplotlib seaborn torch tqdm

2. Open Notebook
jupyter notebook Final_Location_classification_on_BLE_hospital_data_with_Ablation_Study.ipynb

3. Update Dataset Paths

Ensure BLE logs and annotation files are correctly referenced in the notebook.

Evaluation Metrics

Accuracy

Precision, Recall, F1-score (per class)

Macro F1-score (primary metric)

Confusion Matrix

Macro F1 is used to avoid bias toward dominant classes in highly imbalanced indoor datasets.

Ablation & Baseline Study

## Compared TCN against:

1. Random Forest

2. Support Vector Machine

3. Multi-Layer Perceptron

4. k-Nearest Neighbors

5. Logistic Regression

Demonstrates the importance of temporal modeling for BLE-based localization.

## Applications

Smart nursing homes

Elderly monitoring systems

Indoor healthcare analytics

Context-aware assistive systems

## Future Work

Leave-One-Day-Out cross-validation

Adaptive temporal windowing

Beacon selection strategies

Temporal decoding constraints

Cross-facility generalization

## Acknowledgments

ABC 2026 Activity and Location Recognition Challenge

Real-world nursing care facility data contributors
