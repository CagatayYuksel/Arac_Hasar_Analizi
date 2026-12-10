"""Demo web sayfasını başlatır.

Kullanım:
    python scripts/demo.py            # yalnızca bu bilgisayardan: http://localhost:8000
    python scripts/demo.py --phone    # aynı Wi-Fi'daki telefondan da açılır
"""
import argparse
import socket
from pathlib import Path

from hasar.pipeline import load_analyzer
from hasar.web import create_server


def lan_address() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect(("10.255.255.255", 1))  # paket gönderilmez, yalnızca yerel adres seçilir
        return probe.getsockname()[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts-weights", type=Path, default=Path("runs/parts-fliplr0-r2/weights/best.pt"))
    parser.add_argument("--damage-weights", type=Path, default=Path("runs/damage/weights/best.pt"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--phone", action="store_true", help="aynı ağdaki cihazlara da aç")
    args = parser.parse_args()

    analyze_image = load_analyzer(args.parts_weights, args.damage_weights, args.device)
    server = create_server(analyze_image, "0.0.0.0" if args.phone else "127.0.0.1", args.port)
    print(f"Bu bilgisayarda: http://localhost:{args.port}", flush=True)
    if args.phone:
        print(f"Telefonda      : http://{lan_address()}:{args.port}", flush=True)
        print("Dikkat: aynı ağdaki herkes bu sayfayı açabilir.", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
