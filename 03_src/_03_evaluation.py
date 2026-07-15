
import numpy as np
import pandas as pd
import regex
from _02_training import results

#--------------------------------------------------------------
# Define "parse" and "score" functions
#--------------------------------------------------------------
def parse(array):
    """
    Parse the "y_test" and "predictions" arrays from the results dataframe.

    This function separates spectral classification codes (like G5III) into subparts in order to convert each
    part into a number and then calculate a score for each code. Spectral codes have four components:
    - spectral class (O, B, A, F, G, K, M)
    - subclass (0-9)
    - luminosity classes (I, II, III, IV, V)
    - pecularity tags (string, ex: "Si" indicating silicon lines)

    This function creates four arrays for each component of the spectral codes:
    - "main_class" : spectral class letter
    - "subclass": subclass value
    - "lum": luminosity Roman numeral
    - "tags": boolean 0 or 1 indicating the presence or absence of pecularity tags

    Some values in "subclass" and "luminosity" are recorded as "7-8" or "III-IV" to indicate a range. In order to perform 
    calculations they must be split into individual values like (7,8) or (III, IV).

    Then the function can return a dataframe with each component in its own column.
    """

    main_class = [regex.findall(r"(?<!m.*)(?:(?<=\+)[OBAFGKM]|[OBAFGKM](?=[\dmp]))",s) for s in array]
    subclass = [regex.findall(r"(?<!m.*)(?:[OBAFGKM](\d(?:[\.-]\d)?))",s) for s in array]
    lum = [regex.findall(r"(?<![CN].*)(I+(?:V+)?|V+)",s) for s in array]
    tags = array.str.contains(r"[a-z]|(?![OBAFGKM])[A-Z]]", regex=True).astype(int)

    for i, lst in enumerate(subclass):
        subclass[i] = [float(n) for x in lst for n in (x.split("-") if "-" in x else [x])]

    for i, lst in enumerate(lum):
        lum[i] = [n for x in lst for n in (x.split("-") if "-" in x else [x])]

    return pd.DataFrame({"main_class" : main_class,
                           "subclass" : subclass,
                           "luminosity" : lum,
                           "pecularity_tags" : tags,
                           })

def score(df):
    """
    This function takes a dataframe of parsed spectral codes and calculates a score for each code. Then the
    difference in score between "y_test" spectral codes and the predicted spectral codes can be calculated to
    determine how well the model performed.

    "scoresmap" is a dictionary defining a number value for each spectral class letter and luminosity Roman numeral.

    The function converts spectral letters and luminosity Roman numerals into numeric values based on the "scoresmap" 
    dictionary before converting subclass integer strings to true numeric values (i.e. "6" to 6.0).

    For stars that were a part of a cluster and reported more than one class, subclass or luminosity (i.e. [K, G]) the
    numeric values must be averaged to get the general class value ([K,G] becomes [5,4] and then [9]).

    Before summing, weights were applied to ensure less important components like pecularity tags don't skew the score.
    - "main_class" weight is 1
    - "subclass" weight is 0.2
    - "luminosity" weight is 0.5
    - "pecularity_tags" weight is 0.1

    Then all components can be summed to return an array of scores for all spectral codes.
    """
    scoresmap = {"O": 0, "B": 1, "A": 2, "F": 3, "G": 4, "K": 5, "M": 6,"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5}
    parsed = df.copy()
    
    parsed["main_class"] = parsed["main_class"].apply(lambda element: [float(scoresmap[x]) for x in element])
    parsed["luminosity"] = parsed["luminosity"].apply(lambda element: [float(scoresmap[x]) for x in element])
    
    parsed["subclass"] = parsed["subclass"].apply(lambda element:[float(x) for x in element])
    
    parsed["main_class"] = parsed["main_class"].apply(lambda element: sum(element) / len(element) if len(element)> 0 else None)
    parsed["subclass"] = parsed["subclass"].apply(lambda element: sum(element) / len(element) if len(element) >0 else None)
    parsed["luminosity"] = parsed["luminosity"].apply(lambda element: sum(element) / len(element) if len(element)>0 else None)
    
    score = 1 * parsed["main_class"] + 0.2 * parsed["subclass"] + 0.5 * parsed["luminosity"] + 0.1 * parsed["pecularity_tags"]
    return score

#--------------------------------------------------------------
# Calculate distance scores and correctness for each prediction
#--------------------------------------------------------------
# - Since the model collapsed 1964 highly specific spectral types into 42 more general types, in order to know
#   whether a prediction was correct or not we need to calculate a distance score between true values and predictions.
#   For example, a prediction of "K0III" for a star with a true spectral class of "K1III" should be considered correct 
#   because it is very close to the true value, even though it is not an exact match.
# - After parsing and scoring "y_test" and "predictions", the absolute value of the difference between them is the distance
#   score.

#Parse "y_test" and "predictions" columns
y_test_parsed = parse(results["y_test"])
predictions_parsed = parse(results["predictions"])

# Score each parsed "y_test" and "predictions" column
y_test_scored = score(y_test_parsed)
predictions_scored = score(predictions_parsed)

#Calculate distance between "y_test" and "predictions" scores
distance_score = (predictions_scored - y_test_scored).abs()

#Add distance_score calculation to results table
results["distance_score"] = distance_score

#Add correctness (0 or 1) column to results table   
# - A "correct" prediction was defined as a distance score of < 1.4.
results["correct"] = [int(x <= 1.4) for x in results["distance_score"]]

#--------------------------------------------------------------  
#Evaluate the model using metrics
#--------------------------------------------------------------  
# - Due to the nature of using distance scores to evaluate correctness, different metrics must be used to evaluate
#   the model's performance. Instead of the typical confusion matrix, precision, recall and F1 score evaulation tools,
#   accuracy, error rate, mean distance error, median distance error and severe error rate were used to evaluate
#   the model.

#Calculate accuracy
accuracy = round(float(results["correct"].sum() / results.shape[0]) * 100,2) #80.02

#Calculate error rate
error_rate = round(float((results["correct"] == 0).sum() / results.shape[0]) * 100,2) #19.98

#Calculate mean distance error
mean_distance_error = round(float(results["distance_score"].mean()),2) #0.47

#Calculate median distance error
median_distance_error = round(float(results["distance_score"].median()),2) #0.30

#Calculate severe error rate
# - A "severe error" was defined as distance_score > 2.
severe_error_rate = round(len(results[results["distance_score"] > 2]) / len(results[results["correct"] == 0]) * 100,2) #13.03

metrics = pd.DataFrame({"Accuracy": accuracy,
                        "Error_rate": error_rate,
                        "Mean_distance_error": mean_distance_error,
                        "Median_distance_error": median_distance_error,
                        "Severe_error_rate": severe_error_rate}, index=[0])

