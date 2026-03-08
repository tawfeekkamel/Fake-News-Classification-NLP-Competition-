# Fake News Classification (NLP Competition)

This repository contains the code and models for an NLP competition focused on text classification, specifically identifying fake vs. real news (binary classification). Several machine learning and deep learning models were implemented and compared to achieve the best predictive performance.

## Project Overview

The main objective of this project is to build robust models to classify news articles or headlines as either fake or real. The dataset originally included a minority third class (`label=2`) which was removed to focus purely on the binary classification task (`label=0` vs. `label=1`). 

Three distinct models were constructed, trained, and evaluated:
1. **Random Forest Classifier** (Traditional Machine Learning approach)
2. **LSTM Network** (Deep Learning - Recurrent Neural Network)
3. **Self-Attention Network** (Deep Learning - Transformer-based architecture)

## Dataset

* `xy_train.csv`: The training dataset containing the `ID`, `text`, and `label` columns.
* `x_test.csv`: The testing dataset containing the `ID` and `text` columns used for generating the final competition submissions.

## Data Preprocessing Pipeline

To clean the raw text data and prepare it for modeling, the following preprocessing steps were applied using `nltk` and `keras`:
1. **Tokenization**: Splitting the sentences into individual words/tokens.
2. **Stop Word Removal**: Filtering out common English stop words to reduce noise.
3. **Punctuation and Special Character Removal**: Using Regular Expressions (`re`) to keep only alphabetical characters.
4. **Lemmatization**: Reducing words to their root/base forms using `WordNetLemmatizer`.
5. **Padding & Sequence Formatting**: Words were converted into numeric indexes based on a learned vocabulary (size: 78,052) and padded to a maximum sequence length of 20 to ensure uniform input shape for the neural networks.

## Models Implemented

### 1. Random Forest Classifier
- Hyperparameter tuning was performed using `GridSearchCV`.
- Optimized for `n_estimators`, `max_depth`, `min_samples_split`, and `min_samples_leaf`.

### 2. LSTM (Long Short-Term Memory) Network
- **Architecture**: `Embedding` Layer -> `LSTM` (128 units) -> `Dense` (20 units, ReLU) -> `Dropout` (0.5) -> `GlobalAveragePooling1D` -> `Dense` (1 unit, Sigmoid).
- **Optimization**: Adam optimizer (learning rate = 0.0001) with Early Stopping.

### 3. Self-Attention Neural Network
- **Architecture**: `Embedding` Layer -> `MultiHeadAttention` (4 heads) -> `LayerNormalization` -> `GlobalAveragePooling1D` -> `Dropout` (0.5) -> `Dense` (64 units, ReLU) -> `Dropout` (0.5) -> `Dense` (1 unit, Sigmoid).
- **Optimization**: Adam optimizer (learning rate = 0.0001) with Early Stopping.

## Evaluation and Results

The models were evaluated primarily using the **ROC AUC (Receiver Operating Characteristic - Area Under Curve)** score on a 20% validation split.

* **Random Forest ROC AUC:** ~0.971
* **Attention Model ROC AUC:** ~0.906
* **LSTM Model ROC AUC:** ~0.890

*(Note: Random Forest outperformed the deep learning configurations on this specific dataset partition and sequence length)*

## Submissions

The script automatically generates three binary submission files ready for the competition platform:
* `submission_rf_binary.csv`
* `submission_lstm_binary.csv`
* `submission_attention_binary.csv`

## Dependencies

* Python 3.x
* pandas
* numpy
* scikit-learn
* nltk
* tensorflow / keras
* re

## How to Run

1. Ensure all dependencies are installed.
2. Download the required NLTK corpora:
   ```python
   import nltk
   nltk.download('stopwords')
   nltk.download('punkt')
   nltk.download('wordnet')
   ```
3. Run the Jupyter Notebook `Untitled5_fixed.ipynb`.
4. The script will automatically process the data, train the models, evaluate them, and output the `.csv` submission files in the root directory.
