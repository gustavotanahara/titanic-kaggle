from features import limpeza_de_dados
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
import joblib
import pandas as pd

SEED = 1

df = pd.read_csv("train.csv")

X_treino, Y_treino = limpeza_de_dados(df)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

treinamento = Pipeline([
    ("transformar", ColumnTransformer([ 
        ("mediana", SimpleImputer(strategy="median"), ["Age", "Fare", "Family_size", "Pclass"]),
        ("categorias", Pipeline([
        ("moda", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))]), ["Sex", "Embarked", "Alone"])])),
    ("rfc", RandomForestClassifier(n_estimators=300, random_state=67, max_depth=14, min_samples_leaf=8))])

treinamento.fit(X_treino, Y_treino)
joblib.dump(treinamento, "model.joblib")

