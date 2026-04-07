import sqlite3
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from category_encoders import OneHotEncoder
from IPython.display import VimeoVideo
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.utils.validation import check_is_fitted

warnings.simplefilter(action="ignore", category=FutureWarning)

def wrangle(db_path):
    # Connect to database
    conn = sqlite3.connect(db_path)

    # Construct query
    query = """
        SELECT distinct(i.building_id) AS b_id,
           s.*,
           d.damage_grade
        FROM id_map AS i
        JOIN building_structure AS s ON i.building_id = s.building_id
        JOIN building_damage AS d ON i.building_id = d.building_id
        WHERE district_id = 4
    """

    # Read query results into DataFrame
    df = pd.read_sql(query,conn,index_col="b_id") #converting the id column to b_id name

    #taking out the leaky column names, who suggest the info about the post earthquake
    col = [col for col in df.columns if "post_eq" in col]
    df["damage_grade"]=df["damage_grade"].str[-1].astype(int)

    #True=>1 means severe damage, false=>0 means not severe
    df["severe_damage"] = (df["damage_grade"]>3).astype(int) #as, for now, we're only interested if the damage is saviour or nor
    col.append("damage_grade")  #so remove the original damage_grade column

    #droping multicollinear columns
    col.append("count_floors_pre_eq")

    #droping high cardinality column
    col.append("building_id")
    #droping the selected columns
    df.drop(columns=col,inplace=True)

     #replacing outliers with mean
    mean_age = round(df["age_building"].mean(),2)
    mean_plinth_area = round(df["plinth_area_sq_ft"].mean(),2)
    df.loc[df["age_building"]>200,"age_building"] = mean_age 
    df.loc[df["plinth_area_sq_ft"]>2000,"plinth_area_sq_ft"] = mean_plinth_area

    
    return df

df = wrangle("Database/nepal.sqlite")

#for Logistic 
target = "severe_damage"
X = df[["superstructure","foundation_type","age_building","other_floor_type","plinth_area_sq_ft"]]
y = df["severe_damage"]

X_train, X_test, y_train, y_test = train_test_split(
    X,y, test_size=0.2,random_state=42#to keep the same data in train and test split everytime, and 42 is random number
)

acc_baseline = y_train.value_counts(normalize=True).max()

# Build model
lr_model = make_pipeline(
    OneHotEncoder(use_cat_names=True),
    LogisticRegression()
)
# Fit model to training data
lr_model.fit(X_train,y_train)

# acc_train = accuracy_score(y_train,model.predict(X_train))
# acc_test = model.score(X_test,y_test)

# y_train_pred_proba = model.predict_proba(X_train)
# print(y_train_pred_proba[:5])
# #left col=negetive class, right col=positive class


#for Decision Tree
from category_encoders import OrdinalEncoder
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.pipeline import Pipeline, make_pipeline

# Build Model
dt_model = make_pipeline(
    OrdinalEncoder(), DecisionTreeClassifier(max_depth=5,random_state=42)
)
# Fit model to training data
dt_model.fit(X_train,y_train)


import pickle

# Assuming your trained models are named 'dt_model' and 'lr_model'
# The 'wb' means "write binary"
pickle.dump(dt_model, open('decision_tree.pkl', 'wb'))
pickle.dump(lr_model, open('logistic_regression.pkl', 'wb'))
