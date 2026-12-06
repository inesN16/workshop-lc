import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score

# 1. Carregar e juntar os dados
print("A carregar dados...")
df_normal = pd.read_csv("datasets/biflow_features/biflow_normal.csv")
df_brute = pd.read_csv("datasets/biflow_features/biflow_mqtt_bruteforce.csv")
df = pd.concat([df_normal, df_brute], ignore_index=True)

# Limpar valores nulos ou infinitos se existirem
df = df.replace([np.inf, -np.inf], np.nan).dropna()

X = df.drop(columns=['is_attack'])
y = df['is_attack']

# 2. Divisão 80/20 estratificada ANTES de qualquer transformação (evita data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Colunas identificadoras estáticas
colunas_ip = ['ip_src', 'ip_dst', 'prt_src', 'prt_dst']

# Preparar versões Baseline (com IPs) e Limpa (sem IPs)
X_train_base = X_train.copy()
X_test_base = X_test.copy()

X_train_limpo = X_train.drop(columns=colunas_ip)
X_test_limpo = X_test.drop(columns=colunas_ip)

# Função para avaliar com 5-Fold Cross-Validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
metricas = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']

def avaliar_modelo(nome, modelo, X_tr, y_tr, X_te, y_te, com_ips=False):
    if com_ips:
        # Codificar IPs dentro do pipeline para não haver data leakage
        cat_cols = X_tr.select_dtypes(include=['object']).columns.tolist()
        prep = ColumnTransformer(
            transformers=[('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), cat_cols)],
            remainder='passthrough'
        )
        pipe = Pipeline([('prep', prep), ('clf', modelo)])
    else:
        pipe = modelo

    # Validação Cruzada 5-fold no treino
    scores = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=metricas, n_jobs=-1)
    
    # Treinar no conjunto de treino completo e testar nos 20% guardados
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)
    
    print(f"\n================ {nome} ================")
    print(f"5-Fold CV | Raw Accuracy: {scores['test_accuracy'].mean():.4f} | "
          f"Precision: {scores['test_precision_macro'].mean():.4f} | "
          f"Recall: {scores['test_recall_macro'].mean():.4f} | "
          f"Macro F1: {scores['test_f1_macro'].mean():.4f}")
    print(f"Teste 20% | Raw Accuracy: {accuracy_score(y_te, y_pred):.4f} | "
          f"Macro F1: {f1_score(y_te, y_pred, average='macro'):.4f}")
    return pipe

# 3. Correr Experiência 1: Baseline vs Modelos Limpos
rf_base = avaliar_modelo("Baseline - Random Forest (Com IPs)", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1), X_train_base, y_train, X_test_base, y_test, com_ips=True)
xgb_base = avaliar_modelo("Baseline - XGBoost (Com IPs)", XGBClassifier(random_state=42, n_jobs=-1, eval_metric='logloss'), X_train_base, y_train, X_test_base, y_test, com_ips=True)

rf_limpo = avaliar_modelo("Limpo - Random Forest (Sem IPs)", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1), X_train_limpo, y_train, X_test_limpo, y_test, com_ips=False)
xgb_limpo = avaliar_modelo("Limpo - XGBoost (Sem IPs)", XGBClassifier(random_state=42, n_jobs=-1, eval_metric='logloss'), X_train_limpo, y_train, X_test_limpo, y_test, com_ips=False)

# 4. Correr Experiência 2: Gráfico SHAP para o Random Forest Limpo
print("\nA gerar gráfico SHAP (pode demorar alguns segundos)...")
amostra_shap = X_test_limpo.sample(n=min(300, len(X_test_limpo)), random_state=42)
explainer = shap.TreeExplainer(rf_limpo)
shap_values = explainer.shap_values(amostra_shap)

# Selecionar apenas os valores da classe 1 (Ataque)
if isinstance(shap_values, list):
    sv_ataque = shap_values[1]
elif shap_values.ndim == 3:
    sv_ataque = shap_values[:, :, 1]
else:
    sv_ataque = shap_values

plt.figure(figsize=(10, 6))
shap.summary_plot(sv_ataque, amostra_shap, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig("shap_mqtt_limpo.png", dpi=300)
print("Concluído! Gráfico guardado como 'shap_mqtt_limpo.png'.")

# Gráfico SHAP da Baseline (Com IPs) para comparar Antes vs Depois
print("A gerar gráfico SHAP da Baseline (MQTT-IoT-IDS2020)...")
amostra_b = X_test_base.sample(n=min(300, len(X_test_base)), random_state=42)
prep_b = rf_base.named_steps['prep']
clf_b = rf_base.named_steps['clf']

amostra_b_trans = prep_b.transform(amostra_b)
nomes_b = [c.replace('cat__', '').replace('remainder__', '') for c in prep_b.get_feature_names_out()]
amostra_b_df = pd.DataFrame(amostra_b_trans, columns=nomes_b)

explainer_b = shap.TreeExplainer(clf_b)
sv_b = explainer_b.shap_values(amostra_b_df)
if isinstance(sv_b, list):
    sv_b = sv_b[1]
elif sv_b.ndim == 3:
    sv_b = sv_b[:, :, 1]

plt.figure(figsize=(10, 6))
shap.summary_plot(sv_b, amostra_b_df, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig("shap_mqtt_baseline.png", dpi=300)
print("Guardado como 'shap_mqtt_baseline.png'!")