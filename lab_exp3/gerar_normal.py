import time, random
import paho.mqtt.client as mqtt

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="sensor_01")
client.username_pw_set("sensor1", "senha_segura_123")
client.connect("mosquitto", 1883, 60)
client.loop_start()

print("A enviar tráfego normal durante 20s...")
fim = time.time() + 20
topicos = ["cidade/transito", "cidade/ar", "cidade/iluminacao"]
while time.time() < fim:
    client.publish(random.choice(topicos), f'{{"v": {random.randint(10,90)}}}', qos=0)
    time.sleep(0.1)

client.loop_stop()
client.disconnect()
print("Normal concluído!")
