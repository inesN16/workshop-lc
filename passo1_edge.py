import os
import pandas as pd

pasta = "datasets/archive/Edge-IIoTset dataset/Selected dataset for ML and DL"
caminho_csv = os.path.join(pasta, "ML-EdgeIIoT-dataset.csv")

# 1. Ler só as primeiras 5 linhas para ver as colunas sem rebentar a memória
df_head = pd.read_csv(caminho_csv, nrows=5, engine='python')
print("--- Colunas disponíveis ---")
print(list(df_head.columns))

# 2. Ler apenas a coluna Attack_type para ver os ataques disponíveis
df_ataques = pd.read_csv(caminho_csv, usecols=['Attack_type'], engine='python')
print("\nTotal de linhas:", len(df_ataques))
print("\n--- Tipos de Ataque disponíveis ---")
print(df_ataques['Attack_type'].value_counts())