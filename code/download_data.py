"""Fetch the five public datasets into data/ (or $AFB_NSLA_DATA_DIR) and verify SHA-256.

    python code/download_data.py            # everything, about 1.8 GB
    python code/download_data.py nsl unsw   # a small subset (names: nsl unsw cic ton cic18)

The files come from public mirrors; the checksums pin the exact bytes used in the paper.
"""

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

GH = "https://raw.githubusercontent.com"
NSL, UNSW = f"{GH}/defcom17/NSL_KDD/master", f"{GH}/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification"
HF = "https://huggingface.co/datasets"
CIC, CIC18 = f"{HF}/c01dsnap/CIC-IDS2017/resolve/main", f"{HF}/c01dsnap/CIC-IDS2018/resolve/main"
FILES = {
    "nsl": [
        ("nsl_kdd/KDDTrain+.txt", f"{NSL}/KDDTrain%2B.txt", "1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95"),
        ("nsl_kdd/KDDTest+.txt", f"{NSL}/KDDTest%2B.txt", "fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84"),
    ],
    "unsw": [
        ("unsw_nb15/UNSW_NB15_training-set.csv", f"{UNSW}/UNSW_NB15_training-set.csv", "bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa"),
        ("unsw_nb15/UNSW_NB15_testing-set.csv", f"{UNSW}/UNSW_NB15_testing-set.csv", "734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559"),
    ],
    "cic": [
        (f"cicids2017/{f}.pcap_ISCX.csv", f"{CIC}/{f}.pcap_ISCX.csv", h)
        for f, h in (
            ("Tuesday-WorkingHours", "52b8692ae8c7d2ed04671fe2b98335693c0a92c7ab157d8c8b534d6523080851"),
            ("Thursday-WorkingHours-Morning-WebAttacks", "d67066211fb1689c78406f1506f4c44704ecb92088353d5c96d96d6474eb819d"),
            ("Friday-WorkingHours-Morning", "53a41c24d570ea83b7ac55b2e94df94e7a8216aeb80a2af0246b6bc8bb543000"),
            ("Friday-WorkingHours-Afternoon-DDos", "6ff1580f5f81c0ae28a26f7631721018577f5f7c5e0feac28b795fcfe7b411ee"),
        )
    ],
    "ton": [
        ("toniot/train_test_network.csv", f"{HF}/codymlewis/TON_IoT_network/resolve/main/train_test_network.csv", "26ddc513552de36de6428b2e578efaed2b57504c716dfba847cc0109a64e1974"),
    ],
    "cic18": [
        (f"cicids2018/{f}_TrafficForML_CICFlowMeter.csv", f"{CIC18}/{f}_TrafficForML_CICFlowMeter.csv", h)
        for f, h in (
            ("Wednesday-14-02-2018", "acff8bc61376ee031d80878ee6099e0b1a87a1bd711d8068298421418c9f8147"),
            ("Wednesday-21-02-2018", "a5f4a1c2689e0aa6566c03a58466de9c407c0be0cbd3cc69306544026611be04"),
            ("Friday-23-02-2018", "d0a7f5059d9823b6e9b392b759e306481a3502d190dea7a1b5502ae079ea069b"),
            ("Friday-02-03-2018", "d96f38e7496aba83475031e6fb8c6fdf1abf6aa1b71325a917798f3c7de93de1"),
        )
    ],
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def main(names):
    root = Path(os.environ.get("AFB_NSLA_DATA_DIR") or Path(__file__).resolve().parent.parent / "data")
    for name in names or FILES:
        for rel, url, digest in FILES[name]:
            path = root / rel
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                print("downloading", rel, flush=True)
                tmp = path.with_suffix(".part")
                urllib.request.urlretrieve(url, tmp)
                os.replace(tmp, path)
            if sha256(path) != digest:
                sys.exit(f"checksum mismatch: {path}")
            print("ok", rel, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
