# Multilingual News Topic Classification

Multinomial logistic regression in PyTorch for classifying news articles by topic in English, isiXhosa and chiShona, using Bag-of-Words (BoW) and TF-IDF features.

The project covers text preprocessing, model implementation, hyperparameter tuning, convergence analysis, softmax weight interpretation, class-imbalance experiments for isiXhosa, bilingual training and final evaluation.

## Key Results
| Language | Features | Test Accuracy | Macro F1 |
|---|---|---|---|
| English | BoW | 89.24% | 88.72% |
| isiXhosa | BoW | 89.90% | 80.46% |
| chiShona | BoW | 91.33% | 91.42% |

- Bag-of-Words outperformed TF-IDF for all three languages, by the widest margin for isiXhosa.
- Upsampling the minority isiXhosa classes was the most effective intervention: 91.58% accuracy and 84.81% macro F1.
- Bilingual training (isiXhosa + English or chiShona) gave small gains but did not beat targeted rebalancing.

## What the Notebook Covers
- Loads and preprocesses English, isiXhosa and chiShona news data
- Implements multinomial logistic regression as a PyTorch `nn.Module`
- Builds Bag-of-Words and TF-IDF feature representations
- Tunes learning rate, batch size, vocabulary size and minimum document frequency
- Analyses convergence and selects a common training horizon of 25 epochs
- Interprets learned softmax weights for English features
- Investigates isiXhosa class imbalance using upsampling and downsampling
- Trains bilingual isiXhosa + chiShona and isiXhosa + English models with tuned shared vocabularies
- Reports accuracy, micro- and macro-averaged precision, recall and F1, and confusion matrices

## Experimental Procedure
- Feature extractors are fitted on training data only.
- Hyperparameters, sampling rates and vocabulary sizes are selected using the development set.
- Test sets are held out until all modelling choices are fixed.
- The class-imbalance experiments reuse the best tuned isiXhosa feature extractor and model settings, so the effect of sampling is isolated.
- Bilingual training fits a new shared feature extractor on the combined training data for each language pairing and evaluates the model separately on each language's test set.

## Requirements
- Python 3
- Jupyter Notebook or JupyterLab
- PyTorch, NumPy, pandas, Matplotlib, scikit-learn

```bash
pip install -r requirements.txt
```

## Dataset Setup
The dataset is not included in this repository. Place a `news-dataset` folder in the same directory as the notebook, containing `eng/`, `xho/` and `sna/` subfolders, each with `train.tsv`, `dev.tsv` and `test.tsv`.

## Running the Notebook
1. Open `news_topic_classification.ipynb` in Jupyter Notebook or JupyterLab.
2. Restart the kernel and run all cells from top to bottom.

Full hyperparameter tuning and the larger bilingual vocabulary experiments can take a while to run.

## Reproducibility
- A fixed random seed of `42` is used for all experiments.
- Resampling operations use a fixed `random_state`.

## Files
- `news_topic_classification.ipynb`: implementation, experiments and evaluation
- `requirements.txt`: Python dependencies

## Author
Gianni Roman
