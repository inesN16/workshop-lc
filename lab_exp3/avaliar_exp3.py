import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, f1_score, classification_report

df_norm = pd.read_csv("capturas/normal.csv", dtype=str)
df_norm["y_true"] = 0

df_dic = pd.read_csv("capturas/dicionario.csv", dtype=str)
df_dic["y_true"] = 1

df_dos = pd.read_csv("capturas/dos.csv", dtype=str)
df_dos["y_true"] = 2

df = pd.concat([df_norm, df_dic, df_dos], ignore_index=True)
df = df.rename(columns={"ip.src": "ip.src_host", "ip.dst": "ip.dst_host"})

print(f"Total de pacotes capturados: {len(df)}")
print(df["y_true"].value_counts().rename({0: "Normal", 1: "Dicionário", 2: "DoS"}))

y_true = df["y_true"]
X_raw = df.drop(columns=["y_true"]).copy()

def para_numero(serie):
    def conv(v):
        if pd.isna(v):
            return 0.0
        s = str(v).strip()
        if s in ("", "False", "false"):
            return 0.0
        if s in ("True", "true"):
            return 1.0
        if s.lower().startswith("0x"):
            try:
                return float(int(s, 16))
            except ValueError:
                return 0.0
        try:
            return float(s)
        except ValueError:
            return 0.0
    return serie.map(conv).astype(np.float32)

def alinhar_com_modelo(df_in, modelo):
    X = df_in.copy()
    cols_cat = set()
    if hasattr(modelo, "steps"):
        for _, step in modelo.steps[:-1]:
            if hasattr(step, "transformers_"):
                for nome_t, trans, cols in step.transformers_:
                    if "cat" in nome_t.lower() or "ord" in str(trans).lower() or "onehot" in str(trans).lower():
                        cols_cat.update(cols)

    if hasattr(modelo, "feature_names_in_"):
        for c in modelo.feature_names_in_:
            if c not in X.columns:
                X[c] = "0"
        X = X[list(modelo.feature_names_in_)]

    for col in X.columns:
        if col in cols_cat:
            X[col] = X[col].fillna("0").astype(str)
        else:
            X[col] = para_numero(X[col])
    return X

modelos = [
    ("Baseline - Random Forest (Com IPs)", "../modelo_rf_baseline.pkl"),
    ("Baseline - XGBoost (Com IPs)",       "../modelo_xgb_baseline.pkl"),
    ("Limpo - Random Forest (Sem IPs)",    "../modelo_rf_limpo.pkl"),
    ("Limpo - XGBoost (Sem IPs)",          "../modelo_xgb_limpo.pkl"),
]

for nome, caminho in modelos:
    modelo = joblib.load(caminho)
    X_dados = alinhar_com_modelo(X_raw, modelo)
    y_pred = modelo.predict(X_dados)
    print(f"\n================ {nome} ================")
    print(f"Raw Accuracy: {accuracy_score(y_true, y_pred):.4f} | "
          f"Macro F1: {f1_score(y_true, y_pred, average='macro'):.4f}")
    print(classification_report(y_true, y_pred, target_names=['Normal', 'Dicionário', 'DoS'], digits=4, zero_division=0))
