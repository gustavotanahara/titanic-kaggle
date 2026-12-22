import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

df_treino_original = pd.read_csv("train.csv")
df_teste_original = pd.read_csv("test.csv")

def limpeza_de_dados(df):
    df = df.drop(columns = ["PassengerId", "Name", "Ticket", "Cabin"])
    df["Sex"] = df["Sex"].replace(["male", "female"], [0, 1])
    df["Family_size"] = df["SibSp"] + df["Parch"] + 1
    df["Alone"] = (df["Family_size"] == 1).astype(int)
    df = df.drop(columns = ["SibSp", "Parch"])
    return df

df_treino = limpeza_de_dados(df_treino_original)
df_teste = limpeza_de_dados(df_teste_original)

X_train = df_treino.drop(columns = "Survived")
Y_train = df_treino["Survived"]

X_test = df_teste
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=67)

pipe_1 = Pipeline([
    ("transformar", ColumnTransformer([
        ("mediana", SimpleImputer(strategy="median"), ["Age", "Fare", "Family_size", "Pclass"]),
        ("categorias", Pipeline([
        ("moda", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))]), ["Sex", "Embarked", "Alone"])])),
    ("rfc", RandomForestClassifier(n_estimators=300, random_state=67, max_depth=14, min_samples_leaf=8))])

pipe_1.fit(X_train, Y_train)
resultados = pipe_1.predict(X_test)

cross_validation = cross_val_score(pipe_1, X_train, Y_train, cv=cv, scoring="accuracy")
print(cross_validation.mean())

resultados_csv = pd.DataFrame({
    "PassengerId": df_teste_original["PassengerId"],
    "Survived": resultados.astype(int)
})

resultados_csv.to_csv("submission.csv", index=False)

