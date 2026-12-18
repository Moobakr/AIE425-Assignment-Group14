"""Restore observed fields locally for verification after running data_prep.py.
Group 14 | Mohamed Waleed (222101448), Mohamed AbuBakr Ali (222101295), Kareem Osama (222101196)
"""
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def restore():
    # Training plus test contains every original user/movie pair exactly once,
    # including validation examples drawn from the training portion.
    lookup = {}
    for split in ("train_full", "test"):
        path = ROOT / "dataset" / "processed" / (split + ".csv")
        with path.open(encoding="utf-8", newline="") as source:
            rows = csv.reader(source)
            next(rows)
            for user, movie, rating, stamp in rows:
                lookup[user, movie] = (rating, stamp)

    schema = json.loads((RESULTS / "local_columns.json").read_text(encoding="utf-8"))
    for relative, spec in schema.items():
        dest = RESULTS / relative
        source = dest.parent / "public" / dest.name
        with source.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            buffer = io.StringIO(newline="")
            writer = csv.DictWriter(buffer, fieldnames=spec["columns"], lineterminator="\n")
            writer.writeheader()
            for row in reader:
                user = row.get("user_id") or row.get("user_u") or row.get("worst_user")
                movie = row.get("neighbor_id") or row.get("item_id") or row.get("worst_item")
                rating, stamp = lookup[user, movie]
                for field, decimal in spec["local"].items():
                    value = rating
                    if field == "rating_v":
                        value = lookup[row["user_v"], movie][0]
                    elif field == "timestamp":
                        value = stamp
                    row[field] = value + (".0" if decimal else "")
                writer.writerow(row)
        data = buffer.getvalue().encode("utf-8")
        if hashlib.sha256(data).hexdigest() != spec["sha256_lf"]:
            raise ValueError(f"Restored data differs from the verified run for {relative}")
        if dest.exists():
            if dest.read_bytes().replace(b"\r\n", b"\n") != data:
                raise FileExistsError(f"Keeping existing local results in {dest}. Use a clean checkout to restore.")
        else:
            dest.write_bytes(data)
    print(f"Verified {len(schema)} local tables against the saved run.")


if __name__ == "__main__":
    restore()
