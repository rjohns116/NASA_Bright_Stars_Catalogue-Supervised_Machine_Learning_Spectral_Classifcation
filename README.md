# 🚀✨ NASA Bright Star Catalogue - Supervised Machine Learning Spectral Classification

## Overview
The goal of this project is to train a machine learning model to correctly classify stars by their spectral class using the `scikit-learn` Python module.

The `BSC5P` table, which contains star properties like **luminosity**, **visual magnitude** and **UBV color**, was used to train and test the model. The `BSC5P` table can be found in the [Bright Star Catalog](https://data.nasa.gov/dataset/bright-star-catalog) on NASA's [Open Data Portal](https://data.nasa.gov/).

## Background
A star's spectral class is a representation of its temperature, including descriptions of its **M-K system** classification, **subclasses**, **luminosity** and other characteristics like **metallicity** and chemical properties (known as **"peculiarity tags"**).

It is useful to know a star's spectral class because it is used to:
   - understand a star's physical properties like **temperature, color** and **luminosity**
   - **compare stars** and study stellar populations and galactic structure with a **standardized language**
   - track a star's **evolutionary history** and **age**
   
After training, the model should be able to interpret data about stars it has never seen before to correctly predict the star's spectral class. 

>Note: This is a supervised learning experiment, meaning the model was trained using labeled data. After making spectral class predictions for unfamiliar stars, the predictions were compared with the star's known spectral class label to evaluate the model's performance.

## Project Structure

```
stars-classification/
│
├── 01_data/
│   ├── 01_raw/
│   │   └── V_50.html
│   └── 02_processed/
│       └── V_50_cleaned.csv
│
├── 02_notebooks/
│   └── exploration.ipynb
│
├── 03_src/
│   ├── _01_cleaning.py
│   ├── _02_training.py
│   └── _03_evaluation.py
│
├── 04_models/
│   └── decision_tree.pkl
|
|── .gitignore
├── README.md
├── requirements.txt 
```
## Installation

Run `pip install -r requirements.txt` to install all of the necessary libraries.

## Data Cleaning

`_01_cleaning.py` was used to transform the original dataset into a processed version ready to train a machine learning model.

**Responsibilities:**
- Load and import the data
- Correct data types
- Calculate **absolute magnitude** (a feature generated from **visual magnitude** and **parallax** distance)
- Handle missing values
- Check for duplicates
- Check for impossible values
- Standardize formatting

## Model Training
 `_02_training.py` was used to train a decision tree model in a **supervised** learning experiment, using **star properties** as features and **spectral class** as the target.

**Responsibilities:**
- Encode categorical data
- Split the data into **training** samples and **test** samples
- Build the **decision tree** classifier model
- Save the model as a `.pkl` file
- Make predictions
- Visualize **predictions** and **true spectral class** values in a dataframe side by side

## Model Evaluation
 `_03_evaluation.py` was used to determine how well the model performed.

**Responsibilities:**
- Define `parse()` and `score()` functions used to convert each spectral class into a **numeric value**
- Calculate the **distance** between each prediction and the true spectral class value as a **distance score**
- Evaluate **correctness** (distance score `<=1.4` is defined as a "correct" prediction)
- Use distance-score metrics (**accuracy, error rate, mean distance error, median distance error** and **severe error rate**) to describe how well the model predicted spectral class for new stars

## Results

**The model correctly predicted spectral class for 80.02% of all test samples.**


Complementary to accuracy rate, the model incorrectly predicted **19.98%** of all test stars.

The average **distance score** between predictions and true spectral class, or **mean distance error,** was **0.47.**

The **median distance error** was **0.30.**

Percentage of errors with a distance score `> 2`, or **severe error rate,** was **13.03%**

Overall the model was able to generate accurate spectral class codes for most stars from the test sample, learning from properties like **luminosity, color, magnitude** and presence of **peculiarity tags** to predict the star's spectral class.

## How To Execute

- Run `python 03_src/_01_cleaning.py` to clean the original `BSC5P` table.
   - **Output:** `V_50_cleaned.csv`
- Run `python 03_src/_02_training.py` to train the decision tree model.
   - **Output:** `decision_tree.pkl` and `results` dataframe
- Run `python 03_src/_03_evaluation.py` to evaluate the model's performance.
   - **Output:** `metrics` summary table

## Acknowledgements

**Data source:** [V_50 Catalog Bibcode](https://cdsarc.cds.unistra.fr/ftp/cats/V/50/) on the Bright Star Catalog [HTML website](https://heasarc.gsfc.nasa.gov/W3Browse/all/bsc5p.html) found on the [Bright Star Catalog](https://data.nasa.gov/dataset/bright-star-catalog) dataset page on NASA's [Open Data Portal](https://data.nasa.gov/).

The project notebook summarizing **data cleaning methods, training protocol** and **model performance** can be found here:

[exploration.ipynb](02_notebooks/exploration.ipynb)

**Tools used:**
- `numpy` and `pandas` arrays, dataframes and exploratory data analysis methods
- `regex` for translating spectral class code strings into numeric values
- `scikit-learn` for splitting the data and training the model
- `pickle` for saving the decision tree model







