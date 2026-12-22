import joblib 
import streamlit as st
import pandas as pd
from features import limpeza_de_dados

X_teste_pre = pd.read_csv("test.csv")

X_teste, _ = limpeza_de_dados(X_teste_pre)

modelo = joblib.load("model.joblib")



series_prob = modelo.predict_proba(X_teste)

series_prob = pd.DataFrame(series_prob)
series_prob = series_prob.rename(columns={0: "Não sobreviveu", 1: "Sobreviveu"})
series_prob.index = series_prob.index + 892


st.title("Probabilidade de sobrevivencia:")

st.markdown("Neste projeto, usei um modelo Random Forest Classifier para prever quais passageiros sobreviveram " \
"ao naufrágio do Titanic, com os dados da competição do Kaggle. Na limpeza, removi as " \
"colunas que não seriam usadas e converti o sexo para valores numéricos. O restante do" \
"pré-processamento ficou em uma pipeline do scikit-learn, que preenche os valores" \
"ausentes de idade e tarifa com a mediana para valores ordinais e a moda para valores categóricos. Assim, as" \
"estatísticas são calculadas apenas com os dados de treino, o que evita vazamento de" \
"dados. Por fim, treinei o modelo e exportei as previsões para o arquivo de submissão.")
st.title("Antes da limpeza dos dados e pipeline:")
st.dataframe(X_teste_pre)

st.title("Depois da limpeza dos dados e pipeline:")
st.dataframe(X_teste)

st.title("Probabilidade de sobrevivencia:")
st.dataframe(series_prob)
