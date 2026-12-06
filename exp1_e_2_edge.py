import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

pasta = "datasets/archive/Edge-IIoTset dataset/Selected dataset for ML and DL"
caminho_csv = os.path.join(pasta, "ML-EdgeIIoT-dataset.csv")

# Ler apenas colunas relevantes (IPs/portas + TCP + MQTT + etiqueta)
colunas_ip = ['ip.src_host', 'ip.dst_host', 'tcp.srcport', 'tcp.dstport']
colunas_comportamento = [
    'tcp.ack', 'tcp.ack_raw', 'tcp.checksum', 'tcp.connection.fin',
    'tcp.connection.rst', 'tcp.connection.syn', 'tcp.connection.synack',
    'tcp.flags', 'tcp.flags.ack', 'tcp.len', 'tcp.seq',
    'mqtt.conack.flags', 'mqtt.conflag.cleansess', 'mqtt.conflags',
    'mqtt.hdrflags', 'mqtt.len', 'mqtt.msgtype', 'mqtt.proto_len',
    'mqtt.topic_len', 'mqtt.ver'
]
colunas_uteis = colunas_ip + colunas_comportamento + ['Attack_type']

print("1/4 - A ler apenas as colunas TCP/MQTT do Edge-IIoTset...", flush=True)
df = pd.read_csv(caminho_csv, usecols=colunas_uteis, engine='python', dtype=str)

# Filtrar apenas as 3 classes do trabalho
classes_alvo = {'Normal': 0, 'Password': 1, 'DDoS_TCP': 2}
df = df[df['Attack_type'].isin(classes_alvo.keys())].copy()
y = df['Attack_type'].map(classes_alvo)
X = df.drop(columns=['Attack_type'])

print(f"2/4 - Amostras filtradas: {len(df)}", flush=True)
print(df['Attack_type'].value_counts(), flush=True)

# Converter colunas numéricas para float32 e manter texto/hex como string
for col in X.columns:
    if col in ['ip.src_host', 'ip.dst_host']:
        X[col] = X[col].fillna('0').astype(str)
    else:
        convertido = pd.to_numeric(X[col], errors='coerce')
        if convertido.notna().sum() > len(X) * 0.5:
            X[col] = convertido.fillna(0.0).astype(np.float32)
        else:
            X[col] = X[col].fillna('0').astype(str)

# Divisão 80/20 estratificada ANTES de qualquer transformação (leakage-free)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train_base, X_test_base = X_train.copy(), X_test.copy()
X_train_limpo = X_train.drop(columns=colunas_ip)
X_test_limpo = X_test.drop(columns=colunas_ip)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
metricas = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']

def avaliar_modelo(nome, modelo, X_tr, y_tr, X_te, y_te):
    cat_cols = X_tr.select_dtypes(include=['object']).columns.tolist()
    prep = ColumnTransformer(
        transformers=[('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), cat_cols)],
        remainder='passthrough'
    )
    pipe = Pipeline([('prep', prep), ('clf', modelo)])

    scores = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=metricas, n_jobs=1)
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)

    print(f"\n================ {nome} ================", flush=True)
    print(f"5-Fold CV | Raw Accuracy: {scores['test_accuracy'].mean():.4f} | "
          f"Precision: {scores['test_precision_macro'].mean():.4f} | "
          f"Recall: {scores['test_recall_macro'].mean():.4f} | "
          f"Macro F1: {scores['test_f1_macro'].mean():.4f}", flush=True)
    print(f"Teste 20% | Raw Accuracy: {accuracy_score(y_te, y_pred):.4f} | "
          f"Macro F1: {f1_score(y_te, y_pred, average='macro'):.4f}", flush=True)
    print("\nRelatório por Classe (Teste 20%):", flush=True)
    print(classification_report(y_te, y_pred, target_names=['Normal', 'Dicionário', 'DoS (TCP)'], digits=4), flush=True)
    return pipe

print("3/4 - A treinar e avaliar os modelos...", flush=True)
rf_base = avaliar_modelo("Baseline - Random Forest (Com IPs)", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1), X_train_base, y_train, X_test_base, y_test)
xgb_base = avaliar_modelo("Baseline - XGBoost (Com IPs)", XGBClassifier(random_state=42, n_jobs=1, eval_metric='mlogloss'), X_train_base, y_train, X_test_base, y_test)

rf_limpo = avaliar_modelo("Limpo - Random Forest (Sem IPs)", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1), X_train_limpo, y_train, X_test_limpo, y_test)
xgb_limpo = avaliar_modelo("Limpo - XGBoost (Sem IPs)", XGBClassifier(random_state=42, n_jobs=1, eval_metric='mlogloss'), X_train_limpo, y_train, X_test_limpo, y_test)

'''
print("\n4/4 - A gerar gráfico SHAP do Edge-IIoTset...", flush=True)
amostra = X_test_limpo.sample(n=min(300, len(X_test_limpo)), random_state=42)
prep_limpo = rf_limpo.named_steps['prep']
clf_limpo = rf_limpo.named_steps['clf']

amostra_trans = prep_limpo.transform(amostra)
nomes_cols = [c.replace('cat__', '').replace('remainder__', '') for c in prep_limpo.get_feature_names_out()]
amostra_df = pd.DataFrame(amostra_trans, columns=nomes_cols)

explainer = shap.TreeExplainer(clf_limpo)
shap_values = explainer.shap_values(amostra_df)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, amostra_df, plot_type="bar", class_names=['Normal', 'Dicionário', 'DoS'], show=False)
plt.tight_layout()
plt.savefig("shap_edge_limpo.png", dpi=300)
print("Concluído! Gráfico guardado como 'shap_edge_limpo.png'.", flush=True)
'''

'''
# Gráfico SHAP da Baseline (Com IPs) para comparar Antes vs Depois
print("A gerar gráfico SHAP da Baseline (Edge-IIoTset)...", flush=True)
amostra_b = X_test_base.sample(n=min(300, len(X_test_base)), random_state=42)
prep_b = rf_base.named_steps['prep']
clf_b = rf_base.named_steps['clf']

amostra_b_trans = prep_b.transform(amostra_b)
nomes_b = [c.replace('cat__', '').replace('remainder__', '') for c in prep_b.get_feature_names_out()]
amostra_b_df = pd.DataFrame(amostra_b_trans, columns=nomes_b)

explainer_b = shap.TreeExplainer(clf_b)
shap_values_b = explainer_b.shap_values(amostra_b_df)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values_b, amostra_b_df, plot_type="bar", class_names=['Normal', 'Dicionário', 'DoS'], show=False)
plt.tight_layout()
plt.savefig("shap_edge_baseline.png", dpi=300)
print("Guardado como 'shap_edge_baseline.png'!", flush=True)
'''


# Guardar os 4 modelos para usar na Experiência 3 (Docker)
joblib.dump(rf_base, "modelo_rf_baseline.pkl")
joblib.dump(xgb_base, "modelo_xgb_baseline.pkl")
joblib.dump(rf_limpo, "modelo_rf_limpo.pkl")
joblib.dump(xgb_limpo, "modelo_xgb_limpo.pkl")
print("Modelos guardados com sucesso para a Experiência 3!")