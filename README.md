# titanic-kaggle

### Project in Streamlit
https://gustavotanahara-titanic-kaggle-app-h1gpof.streamlit.app/

## Objective:
Try to predict whether or not a passenger of the Titanic survived based on data such as Age, Sex and etc...

Score using Logistic Regression without applying feature engineering: **0.758**

Score after using a Random Forest Classifier model and applying feature engineering techniques: **0.777**

## What changed:

Started using a Random Forest Classifier model, applied One-Hot Encoding to the "Embarked" feature, added a new feature called "Alone", and replaced "SibSp" and "Parch" with a new feature called "Family Size".

The "Sex" feature was encoded as 0 for male and 1 for female.

The overall cross-validation score was pretty decent, with values around **0.815**.

## What I learned:

I learned about pipelines, One-Hot Encoding, feature engineering, and also how to use pandas more effectively in general.

### What can I improve:

I can probably try other models in the future once I have a better understanding of them, and also work on reducing overfitting.
