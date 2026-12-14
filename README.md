# Machine Learning Project

A machine learning project that brings together three different prediction tasks in one Streamlit application:

1. **Part A – Student Performance:** predict a student's final grade (G3) using regression.
2. **Part B – Fruits-360:** classify a fruit image using image features and clustering.
3. **Part C – SMS Spam:** classify a text message as **ham** or **spam**.

The application loads the trained models saved in the `models/` directory and provides a separate tab for each task.

---

## Project Structure

```text
ml-project-main/
│
├── gui/
│   └── app.py
│
├── models/
│   ├── part_a_knn.joblib
│   ├── part_a_linreg.joblib
│   ├── part_a_meta.json
│   ├── part_b_kmeans.joblib
│   ├── part_b_knn.joblib
│   ├── part_b_logreg.joblib
│   ├── part_b_meta.json
│   ├── part_c_logreg.joblib
│   ├── part_c_svm.joblib
│   └── part_c_meta.json
│
├── part_a_numerical/
│   ├── data/
│   │   └── raw/
│   │       ├── student-mat.csv
│   │       ├── student-por.csv
│   │       └── student.txt
│   ├── part_a_student_performance.ipynb
│   └── part_a_bonus 2.ipynb
│
├── part_b_images/
│   ├── fruits_data/
│   │   ├── Apple Red 1/
│   │   ├── Banana/
│   │   ├── Orange/
│   │   └── Peach/
│   ├── features.py
│   └── part_b_fruits.ipynb
│
└── part_c_text/
    ├── data/
    │   └── raw/
    │       └── SMSSpamCollection
    ├── text_clean.py
    └── part_c_sms_spam.ipynb
```

---

## Datasets

### Part A – Student Performance

- **Task:** Regression.
- **Target:** `G3`, the student's final grade (0–20).
- **Data files:** `student-mat.csv` and `student-por.csv`.
- The two subject datasets are combined, and a `subject` feature distinguishes mathematics from Portuguese.
- **Dataset source:** [UCI Machine Learning Repository – Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance)

### Part B – Fruits-360

- **Task:** Fruit image classification, with an additional K-Means clustering model.
- **Classes included in this project:** Apple Red 1, Banana, Orange and Peach.
- The project uses the image subset stored in `part_b_images/fruits_data/`.
- **Dataset source:** [Fruits-360 – GitHub](https://github.com/Horea94/Fruit-Images-Dataset)

### Part C – SMS Spam Collection

- **Task:** Binary text classification.
- **Labels:** `ham` (normal message) and `spam` (unwanted message).
- **Data file:** `part_c_text/data/raw/SMSSpamCollection`.
- **Dataset source:** [UCI Machine Learning Repository – SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

---

## Models and Methods

### Part A – Student Grade Prediction

Two regression models are provided:

- **Linear Regression**
- **K-Nearest Neighbors (KNN) Regressor**

The preprocessing pipeline handles categorical and numerical columns separately. Categorical variables are one-hot encoded, while numerical variables are standardized. The selected KNN model uses `n_neighbors = 7`.

Saved test-set metrics:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 1.0009 | 1.5131 | 0.8672 |
| KNN Regressor | 1.5324 | 2.2829 | 0.6977 |

### Part B – Fruit Image Classification

The image preprocessing and feature extraction functions are implemented in `part_b_images/features.py` and are shared by the training notebook and GUI.

Main steps:

1. Convert the image to RGB.
2. Resize it to **64 × 64** pixels.
3. Scale pixel values to the range `[0, 1]`.
4. Extract **HOG (Histogram of Oriented Gradients)** features to describe shape and edges.
5. Extract a **32-dimensional HSV colour histogram** from fruit pixels, filtering the white background.

The combined HOG and colour feature vector is used by Logistic Regression and KNN. K-Means uses the HSV colour histogram.

Models:

- Logistic Regression (`C = 100`)
- KNN Classifier (`n_neighbors = 5`)
- K-Means (`n_clusters = 6`), with cluster IDs mapped to fruit labels using the saved metadata.

Saved test-set results:

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9004 | 0.9177 | 0.9172 | 0.9056 |
| KNN | 0.9195 | 0.9211 | 0.9357 | 0.9208 |
| K-Means (mapped) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

The saved test Silhouette score for K-Means is **0.4628**. The cluster-to-label mapping is stored in `models/part_b_meta.json`.

### Part C – SMS Spam Detection

Text preprocessing is implemented in `part_c_text/text_clean.py` and shared by the training notebook and GUI.

Main steps include:

1. Decode HTML entities and remove HTML tags.
2. Convert text to lowercase.
3. Replace URLs, currency amounts and phone numbers with placeholder tokens.
4. Remove remaining numbers, punctuation and symbols.
5. Remove English stopwords and one-letter words.
6. Apply Porter stemming.

The cleaned text is converted into numerical features using **TF-IDF**. The saved models use a vocabulary of **5,590 features**.

Models:

- Logistic Regression (`C = 100`)
- Linear Support Vector Machine (Linear SVM, `C = 1`)

Saved test-set results:

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9884 | 0.9890 | 0.9184 | 0.9524 |
| Linear SVM | 0.9884 | 1.0000 | 0.9082 | 0.9519 |

These values are recorded in the model metadata files. They describe the test split used by the project notebooks.

---

## Installation

Use Python 3.10 or newer if possible.

1. Clone or download this repository.
2. Open a terminal in the project root directory (the directory containing `gui/`, `models/` and the three `part_...` folders).
3. Create and activate a virtual environment (recommended).
4. Install the required packages:

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas scikit-learn matplotlib pillow scikit-image joblib streamlit nltk
```

To run or edit the Jupyter notebooks, also install:

```bash
python -m pip install jupyter
```

---

## Run the GUI

Run this command from the **project root directory**:

```bash
python -m streamlit run gui/app.py
```

Streamlit will print a local address in the terminal and normally open the application in your browser.

### Using the three tabs

#### 1. Part A · Student grade

- Enter the student's information, school details, family background and school-life information.
- Enter the first and second period grades (`G1` and `G2`).
- Click **Predict final grade**.
- The application displays predictions from Linear Regression and KNN.

#### 2. Part B · Fruit image

- Open the fruit image tab.
- Upload a JPG, JPEG or PNG image.
- The application displays predictions from Logistic Regression, KNN and K-Means.

#### 3. Part C · SMS spam

- Open the SMS spam tab.
- Type or paste a message into the text box.
- The application displays the ham/spam predictions from Logistic Regression and Linear SVM.

> **Note:** The GUI expects the saved model files and metadata JSON files to remain inside the `models/` directory. If model files are missing, run the corresponding training notebooks first or restore the model files.

---

## Reproducing the Training Notebooks

The notebooks are organized by task:

| Part | Notebook | Main purpose |
|---|---|---|
| A | `part_a_numerical/part_a_student_performance.ipynb` | Student Performance preprocessing, model training and evaluation |
| A | `part_a_numerical/part_a_bonus 2.ipynb` | Additional/bonus experiments |
| B | `part_b_images/part_b_fruits.ipynb` | Fruit image preprocessing, feature extraction, training and evaluation |
| C | `part_c_text/part_c_sms_spam.ipynb` | SMS cleaning, TF-IDF, training and evaluation |

Run each notebook from its own part directory so its relative data and model paths resolve correctly. The notebooks save trained models and metadata to the shared `models/` directory.

---

## Team Contributions

| Project task | Team members |
|---|---|
| Part A – Student Performance | Abdelrahman Salah, Samir Mohamed |
| Part B – Fruits-360 | Abdelrahman Mohamed, Jonathan Girgis |
| Part C – SMS Spam | Alaa Adel, Hammam Mohamed |
| GUI development and project integration | Samir Mohamed, Abdo Salah |

---

## Notes

- The GUI uses the same fruit feature extraction and SMS text-cleaning functions as the training workflows to keep preprocessing consistent.
- The reported evaluation metrics are test-set results saved in the project's metadata files.
- K-Means is an unsupervised clustering algorithm. Its fruit labels are produced through the cluster-to-label mapping saved in the Part B metadata.
- The model results depend on the dataset subset and train/validation/test split used by the notebooks.
