#!/bin/bash
set -e

echo "=== 0. A iniciar contentores Docker ==="
docker compose up -d
echo "A aguardar 15s pela instalação de dependências nos contentores..."
sleep 15

echo "=== 1. A capturar TRÁFEGO NORMAL ==="
docker exec -d captura tcpdump -i any port 1883 -w /capturas/normal.pcap
sleep 1
docker exec sensor python /app/gerar_normal.py
docker exec captura pkill tcpdump || true
sleep 1

echo "=== 2. A capturar ATAQUE DE DICIONÁRIO ==="
docker exec -d captura tcpdump -i any port 1883 -w /capturas/dicionario.pcap
sleep 1
docker exec atacante python /app/gerar_dicionario.py
docker exec captura pkill tcpdump || true
sleep 1

echo "=== 3. A capturar ATAQUE DE DoS (SYN Flood) ==="
docker exec -d captura tcpdump -i any port 1883 -w /capturas/dos.pcap
sleep 1
docker exec atacante bash -c "timeout 10 hping3 -S -p 1883 -i u1000 mosquitto || true"
docker exec captura pkill tcpdump || true
sleep 1

echo "=== 4. A converter .pcap para .csv ==="
for nome in normal dicionario dos; do
  docker exec captura tshark -r /capturas/${nome}.pcap -Y "tcp.port == 1883" \
    -T fields -E header=y -E separator=, -E quote=d \
    -e ip.src -e ip.dst -e tcp.srcport -e tcp.dstport \
    -e tcp.ack -e tcp.ack_raw -e tcp.checksum -e tcp.connection.fin \
    -e tcp.connection.rst -e tcp.connection.syn -e tcp.connection.synack \
    -e tcp.flags -e tcp.flags.ack -e tcp.len -e tcp.seq \
    -e mqtt.conack.flags -e mqtt.conflag.cleansess -e mqtt.conflags \
    -e mqtt.hdrflags -e mqtt.len -e mqtt.msgtype -e mqtt.proto_len \
    -e mqtt.topic_len -e mqtt.ver > capturas/${nome}.csv
done

echo "=== 5. A avaliar os 4 modelos ==="
python3 avaliar_exp3.py

echo "=== 6. A desligar o laboratório ==="
docker compose down
