import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

#-----------------------------------------------------
# Import "features" table from cleaning.py
#-----------------------------------------------------

from _01_cleaning import features

#-----------------------------------------------------
# Encode categorical data
#-----------------------------------------------------

#Encode categorical IR_flag column and convert to integer 
features["IR_flag"] = features["IR_flag"].replace({True:1, False:0})
features["IR_flag"] = features["IR_flag"].astype(int)

#-----------------------------------------------------
#Train/test split
#-----------------------------------------------------

#Define a dataframe for features and a dataframe for spectral_type target
X = features.iloc[:,1:14]
Y = features.iloc[:,14]

#Use train_test_split to split the dataset into 75% training data and 25% test data
X_train, X_test, y_train, y_test = train_test_split(X,Y,test_size=0.25, random_state=42,shuffle=True)

#-----------------------------------------------------
#Build decision tree classifier model
#-----------------------------------------------------
# - criterion="gini": no need for entropy criterion because we're not expecting highly imbalanced class distribution
# - splitter="best": let the model split on the feature that best reduces impurity
# - max_depth=6: after 6 layers, the tree must stop separating nodes and make a classification
# - min_samples_split=10: there must be 10 samples in order to split the node
# - min_samples_leaf=5: after a split the leaf must have 5 samples
# - random_state=42: generates the same tree every time for reproducibility

clf = DecisionTreeClassifier(criterion="gini",splitter="best",max_depth=6,min_samples_split=10,min_samples_leaf=5,random_state=42)
clf.fit(X_train,y_train)

#-----------------------------------------------------
# Save the model
#-----------------------------------------------------

with open("04_models/decision_tree", "wb") as f:
    pickle.dump(clf, f)

#-----------------------------------------------------
# Make predictions
#-----------------------------------------------------
predictions = clf.predict(X_test)

#Check length
len(predictions) #1997: matches number of values in X_test

#Check number of unique categories
len(np.unique(predictions)) #42: the model generalized 1964 highly specific spectral classes down to 42

#-------------------------------------------------------
#Visualize "y_test" and "predictions" next to each other
#-------------------------------------------------------

results = pd.DataFrame({"y_test": y_test,
                        "predictions": predictions})

results = results.reset_index(drop=True)













