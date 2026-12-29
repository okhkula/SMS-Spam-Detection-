# 📱 SMS Spam Detection

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)

A neural network that classifies SMS messages as **spam** or **ham** (legitimate), built with TensorFlow/Keras. This was a group project for the Programming for Data Analytics 2 (PDA2) course.

The final model reaches **97.78% accuracy** and a **91.12% spam F1-score** on a held-out test set.

## 📊 Results

Test set of 1,034 messages, using a 0.5 decision threshold:

| Metric | Score |
|---|---|
| Accuracy | 97.78% |
| Precision (spam) | 92.19% |
| Recall (spam) | 90.08% |
| F1-score (spam) | 91.12% |
| Baseline accuracy (always predict ham) | 87.33% |

**Confusion matrix**

| | Predicted ham | Predicted spam |
|---|---|---|
| **Actual ham** | 893 | 10 |
| **Actual spam** | 13 | 118 |

![Confusion matrix on the test set](images/confusion-matrix.png)

The main weakness is missed spam: 13 of the 131 spam messages were classified as ham.

## 🗃️ Dataset

The project uses the [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) from the UCI Machine Learning Repository.

| | Messages | Ham | Spam |
|---|---|---|---|
| Original | 5,572 | 4,825 | 747 |
| After removing 403 duplicates | 5,169 | 4,516 | 653 |

The dataset is not included in this repository.

## 🔍 How it works

1. **Cleaning:** remove duplicates, lowercase the text, replace URLs and email addresses with tokens, and strip special characters.
2. **Splitting:** stratified split into 3,308 training, 827 validation and 1,034 test messages.
3. **Feature extraction:** convert messages to integer sequences (vocabulary limit 10,000) padded to 100 tokens. The tokenizer is fitted on training data only.
4. **Model:** Embedding (32) → GlobalAveragePooling1D → Dense (32, ReLU) → Dropout (0.3) → Dense (1, sigmoid), with 321,089 parameters.
5. **Tuning:** compare 12 configurations, changing one hyperparameter at a time. A learning rate of 0.005 gave the best validation F1-score (0.8955), though all 12 were close (0.8768 to 0.8955).
6. **Evaluation:** score the selected model on the test set, which was not used for model selection.

## ▶️ How to run

The notebook is written for Google Colab.

1. Download the [dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) and unzip it.
2. [Open the notebook in Colab](https://colab.research.google.com/github/okhkula/SMS-Spam-Detection-/blob/main/sms_spam_detection.ipynb).
3. Open **Files** in the left sidebar and upload `SMSSpamCollection` (it should land in `/content`).
4. Select **Runtime → Run all**.

Results may vary slightly between runs and library versions.

After running the notebook, you can classify your own messages:

```python
predict_sms("Congratulations! You have won a free prize. Call now to claim it.")
# Predicted Class: SPAM
# Spam Probability: 99.99%
```

## 🛠️ Built with

Python, TensorFlow/Keras, scikit-learn, pandas, NumPy and Matplotlib

## 👥 Team

| Member | Part |
|---|---|
| Zainab | Dataset collection, exploration and initial cleaning |
| Salma | Text preprocessing |
| Farah | Feature extraction |
| Hanan | Neural network development and training |
| Bibi | Model evaluation and experiments |

## 📄 License

The code is released under the [MIT License](LICENSE). The dataset is licensed separately under CC BY 4.0:

> Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84
