import time
import paho.mqtt.client as mqtt

print("A simular ataque de dicionário durante 20s...")
fim = time.time() + 20
i = 0
while time.time() < fim:
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"brute_{i}")
    c.username_pw_set("admin", f"pass_errada_{i}")
    try:
        c.connect("mosquitto", 1883, 5)
        c.loop(timeout=0.05)
        c.disconnect()
    except Exception:
        pass
    i += 1
print(f"Dicionário concluído! ({i} tentativas)")
