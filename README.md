# Comparing Models for Real Disaster Tweet Classification

Evaluates four model families on the Kaggle *Natural Language Processing with Disaster Tweets* dataset using 5-fold stratified cross-validation and F1 score:
1. **TF-IDF + Logistic Regression**
2. **CNN + Pretrained GloVe Embeddings**
3. **Fine-Tuned BERTweet** (`vinai/bertweet-base`)
4. **Zero-Shot / Few-Shot LLM Prompting**

## Setup
Install dependencies from `requirements.txt` into your active Python/Conda environment, place `train.csv` and `test.csv` in `data/`, and open `notebooks/run_all_experiments.ipynb` in VS Code.

## Report
**Research Report:** [Read the Full Research Report (PDF)](./Research_Report.pdf)