import pandas as pd
import numpy as np

#-----------------------------------------------------
# Load and import the data
#-----------------------------------------------------

#Get tables from HTML source and assign main data table to a variable
tables = pd.read_html("01_data/01_raw/V_50.html")

data = tables[0]

#Trim the dataset to only include feature columns
features = data[["HR ---",
                 "IRflag (r) ---",
                 "Vmag (n) (u) mag",
                 "B-V (u) mag",
                 "U-B (u) mag",
                 "R-I (n) mag",
                 "(n) Parallax arcsec",
                 "SpType (n) ---"
                 ]]

#Clean the column names from new features subset
columns = ["ID",
           "IR_flag",
           "V_mag",
           "B-V_mag",
           "U-B_mag",
           "R-I_mag",
           "Parallax_arcsec",
           "Spectral_type"
           ]

#Assign new column names
features.columns = columns
features.columns = features.columns.str.strip()

#-----------------------------------------------------
# Correct data types
#-----------------------------------------------------

#Convert IR_flag to boolean
features["IR_flag"] = features["IR_flag"].replace({r".*I.*":True}, regex=True).fillna(False)
features["IR_flag"] = features["IR_flag"].astype(bool)

#Convert V_mag to float
# - Values containing "R" or "H" indicate visual magnitude was measured in a different photometric filter. They are not
#   interchangeable with the standard Johnson system values and must be dropped
# - Values with uncertainty flag "?" must also be dropped to reduce noise

features = features[~features["V_mag"].str.contains(r"R|H|\?", regex=True)]
features["V_mag"] = features["V_mag"].astype(float)

#Convert B-V_mag to float after removing rows with uncertainty flags
features = features[~features["B-V_mag"].str.contains(r":|\?")]
features["B-V_mag"] = features["B-V_mag"].astype(float)

#Convert U-B_mag to float after removing rows with uncertainty flags
features = features[~features["U-B_mag"].str.contains(r":|\?")]
features["U-B_mag"] = features["U-B_mag"].astype(float)

#Convert R-I_mag to float
# - Values containing "C" or "E" indicate Cousins or Eggen photometric system type. 
# - Cousins is the modern, standard system type, so rows with Eggen type or uncertainty flags can be dropped for consistency.

features = features[~features["R-I_mag"].str.contains(r":|E")]

#Some values still contain "C" to indicate Cousins, the label can be removed
features["R-I_mag"] = features["R-I_mag"].str.replace(r"C$","",regex=True)
features["R-I_mag"] = features["R-I_mag"].astype(float)

#Convert Parallax_arcsec to float
# - Values containing "D" represent dynamical parallax, which is an estimate.
# - Since the purpose of this column is to calculate absolute magnitude with V_mag, trigonometric parallax is more useful
#   and rows containing "D" can be dropped.

features = features[~features["Parallax_arcsec"].str.contains("D")]
features["Parallax_arcsec"] = features["Parallax_arcsec"].astype(float)

#-----------------------------------------------------
# Absolute magnitude calculation
#-----------------------------------------------------

#Drop rows with 0 or negative parallax_arcsec values
features = features.drop(features[features["Parallax_arcsec"] <= 0].index)

#Convert parallax_arcsec to parallax_parsec
features["Parallax_parcsec"] = round(1 / features["Parallax_arcsec"],3)

#Use parallax_parsec to calculate absolute magnitude with V_mag
features["Absolute_mag"] = features["V_mag"] - 5 * np.log10(features["Parallax_parcsec"]) +5

#Drop parallax_parsec
features = features.drop(columns=["Parallax_parcsec"])

#Move spectral_type to the last column for readability
features.insert(8,"Spectral_type",features.pop("Spectral_type"))

#-----------------------------------------------------
# Handling missing values
#-----------------------------------------------------

# - In this data missingness is meaningful. For example, a star may be missing a V_mag measurement because it is very faint or
#   located in a crowded region. These conditions correlate with other properties like temperature and luminosity, so missingness
#   carries useful information about the star
# - To allow the model to learn from the presence or absence of a value, we can create binary flags for all columns 
#   to treating missingness as a characteristic that can be used to classify the star's spectral type.

#Create binary flags for all columns
columns = ["V_mag",
           "B-V_mag",
           "U-B_mag",
           "R-I_mag",
           "Parallax_arcsec",
           "Absolute_mag"]

for column in columns:
    features[f"has_{column}"] = features[column].notna().astype(int)

    #Impute the median to replace NA values. If the binary flag is 0, the median value will never be considered and is a safe
    #placeholder since models cannot train on NA values

    features[column] = features[column].fillna(features[column].median())

#Drop rows with NA spectral_type 
# - Spectral_type is the target label - if the value is NA, there is no true value to compare the model's prediction to,
#   therefore these rows must be dropped
features = features[features["Spectral_type"].notna()]

#-----------------------------------------------------
# Check for duplicates
#-----------------------------------------------------

#Check for duplicated rows
any(features.duplicated()) #0 duplicated rows 

#Check that number of unique IDs matches number of rows
features["ID"].nunique() #8002 unique IDs, all rows are unique

#-----------------------------------------------------
#Check for impossible values
#-----------------------------------------------------

#Calculate ranges for each feature and compare to scientifically plausible values
features["V_mag"].min() # -1.46
features["V_mag"].max() # 7.96
#Allowed range is -30 to 40, all values are valid

features["B-V_mag"].min() #-0.28
features["B-V_mag"].max() #5.74
#Allowed range is -0.5 to 3.0. Outliers are caused by stars flagged as infrared sources

features["U-B_mag"].min() #-1.11
features["U-B_mag"].max() #7.40
#Allowed range is -1.5 to 2.0. Outliers are caused by stars flagged as infrared sources

features["R-I_mag"].min() #-0.53
features["R-I_mag"].max() #3.71
#Allowed range is -0.5 to 3.0. Outliers are caused by stars flagged as infrared sources

features["Parallax_arcsec"].min() #0.001
features["Parallax_arcsec"].max() #0.375
#Allowed range is 0.00000001 to 1, all values are valid

#-----------------------------------------------------
# Standardize formatting 
#-----------------------------------------------------

#Round values
features["V_mag"] = round(features["V_mag"],2)
features["B-V_mag"] = round(features["B-V_mag"],2)
features["U-B_mag"] = round(features["U-B_mag"],2)
features["R-I_mag"] = round(features["R-I_mag"],2)

features["Parallax_arcsec"] = round(features["Parallax_arcsec"],3)
features["Absolute_mag"] = round(features["Absolute_mag"],3)

#Reset index
features = features.reset_index(drop=True)

#Move flag columns next to original columns
features.insert(3,"has_V_mag",features.pop("has_V_mag"))
features.insert(5,"has_B-V_mag",features.pop("has_B-V_mag"))
features.insert(7,"has_U-B_mag",features.pop("has_U-B_mag"))
features.insert(9,"has_R-I_mag",features.pop("has_R-I_mag"))
features.insert(11,"has_Parallax_arcsec",features.pop("has_Parallax_arcsec"))
features.insert(13,"has_Absolute_mag",features.pop("has_Absolute_mag"))

#Save the cleaned data as a .csv file
features.to_csv("01_data/02_processed/V_50_cleaned.csv")












