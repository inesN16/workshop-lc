import pandas as pd

# Carregar os dois ficheiros do MQTT-IoT-IDS2020
df_normal = pd.read_csv("datasets/biflow_features/biflow_normal.csv")
df_brute = pd.read_csv("datasets/biflow_features/biflow_mqtt_bruteforce.csv")

print("Linhas Normal:", len(df_normal))
print("Linhas Brute-Force:", len(df_brute))
print("\nColunas disponíveis:")
print(list(df_normal.columns))
print("\nPrimeiras 3 linhas:")
print(df_normal.head(3))