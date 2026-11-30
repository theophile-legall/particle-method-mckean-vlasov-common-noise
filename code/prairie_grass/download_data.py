"""Download the run-by-run meteorology of Project Prairie Grass compiled by
L. Janicke (not redistributed here) into data/prairie_grass/raw/.

    python download_data.py
"""
import os
import urllib.request

import pg_data

URL = "https://janicke.de/data/download/prairie.txt"
DEST = os.path.join(pg_data.RAW, "janicke_prairie.txt")


def main():
    if os.path.exists(DEST):
        print("already present:", DEST)
        return
    os.makedirs(pg_data.RAW, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as r:
        data = r.read()
    with open(DEST, "wb") as f:
        f.write(data)
    print("wrote", DEST, f"({len(data)} bytes)")


if __name__ == "__main__":
    main()
