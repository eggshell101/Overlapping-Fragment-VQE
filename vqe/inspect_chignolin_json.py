from pathlib import Path
import json

root = Path("chignolin")

for path in sorted(root.glob("*/*_vqe.json")):
    print("\n" + "=" * 70)
    print(path)
    print("=" * 70)

    with open(path, "r") as f:
        d = json.load(f)

    for key, value in d.items():
        print(f"{key}: {value}")