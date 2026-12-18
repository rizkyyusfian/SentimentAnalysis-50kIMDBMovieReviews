# Movie review sentiment • 50,000 IMDb reviews

How much does combining sparse text features with word embeddings help? In the archived experiments, the SVM with both feature types recorded **89.49% accuracy**, just **0.05 percentage points** above logistic regression with the same feature types. That small gap deserves a repeatability check before choosing the more complex system.

## Recorded results

| Model | Representation | Accuracy | F1 |
|---|---|---:|---:|
| [SVM](metrics/svm.csv) | TF-IDF + Word2Vec | 89.49% | 0.8961 |
| [Logistic regression](metrics/logreg.csv) | TF-IDF + Word2Vec | 89.44% | 0.8958 |
| [Logistic regression](metrics/logreg.csv) | TF-IDF | 89.19% | 0.8939 |
| [BiLSTM](metrics/bilstm.csv) | Sequence model | 88.71% | 0.8873 |
| [Naive Bayes](metrics/naivebayes.csv) | TF-IDF | 85.47% | 0.8558 |

The table quotes the archived CSV reports. The experiments have not been retrained for this summary. Run conditions can differ between the classical and deep learning branches.

```mermaid
flowchart LR
 A[Review text] --> B[Normalize and tokenize]
 B --> C[TF-IDF]
 B --> D[Word2Vec]
 C --> E[Classical classifiers]
 D --> E
 B --> F[BiLSTM]
 E --> G[Accuracy and F1]
 F --> G
```

## Data audit

The original table contains 25,000 positive and 25,000 negative reviews. There are 49,582 distinct review strings, leaving **418 repeated rows** beyond the first copy of each text. The notebooks include an 80/20 row split. A replication should group normalized duplicates before splitting, fit vectorizers only on training data, and evaluate multiple seeds against the same held-out groups.

## Explore locally

[Full notebook](movie-full.ipynb) · [Companion notebook](movie.ipynb) · [Python source](raw.py)

Use a fresh Python environment. These are suggested dependencies from the imports. The original environment was not locked.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab pandas numpy matplotlib seaborn scikit-learn nltk gensim wordcloud torch
jupyter lab movie-full.ipynb
```

Review cells before running. The expected paths are `dataset/IMDB/IMDB Dataset.csv` and `dataset/IMDB/contractions.csv`. NLTK resources may require downloads. Train fresh weights for replication. Skip any cell that loads untrusted pickle or model files.

## Credits

[Muhammad Rizky Yusfian Yusuf](https://github.com/rizkyyusfian) · [MIT for original contributions](LICENSE.md). Review text, data sources and third-party artifacts retain their own terms.
