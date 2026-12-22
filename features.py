import pandas as pd

def limpeza_de_dados(df):
    df = df.drop(columns = ["PassengerId", "Name", "Ticket", "Cabin"], errors="ignore")
    df["Sex"] = df["Sex"].replace(["male", "female"], [0, 1])
    df["Family_size"] = df["SibSp"] + df["Parch"] + 1
    df["Alone"] = (df["Family_size"] == 1).astype(int)
    df = df.drop(columns = ["SibSp", "Parch"])
    X_train = df.drop(columns = "Survived", errors="ignore" )
    Y_train = df["Survived"] if "Survived" in df.columns else None
    return X_train, Y_train