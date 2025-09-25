import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from pathlib import Path

#fn para carregar dataset
@st.cache
def get_data():
    path_to_csv = Path("data.csv")
    return pd.read_csv(path_to_csv)

# treinar o modelo
def train_model():
    data = get_data()
    x = data.drop("MEDV", axis=1)
    y = data["MEDV"]
    rf_regressor = RandomForestRegressor()
    rf_regressor.fit(x, y)
    return rf_regressor

data = get_data()

model = train_model()

st.title("Data App - Prevendo Valores de Imóveis")
st.markdown("Este é um Data App utilizado para exibit a solução de Machine Learning para o problema de predição de valores de imóveis de Boston.")

defaultcols = ["RM", "PTRATIO", "LSTAT","MEDV"]

cols = st.multiselect("Atributos", data.columns.to_list(), default=defaultcols)

st.dataframe(data[cols].head(10))

st.subheader("Distribuição de imóveis por preço")

faixa_valores = st.slider("Faixa de preço", float(data.MEDV.min()), 150., (10.0, 100.0))

dados = data[data['MEDV'].between(left=faixa_valores[0],right=faixa_valores[1])]

f = px.histogram(dados, x="MEDV", nbins=100, title="Distribuição de Preços")
f.update_xaxes(title="MEDV")
f.update_yaxes(title="Total Imóveis")
st.plotly_chart(f)

# Slide 54