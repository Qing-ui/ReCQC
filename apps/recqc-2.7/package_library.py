"""Package a ReCQC SQLite reference as independently compressed Release assets."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from system_library import ASSET, BUFFER, EDITION, FILE_NAME, FORMAT, MANIFEST_NAME, inspect


def package(database, output):
    description = inspect(database)
    assert database.name == FILE_NAME
    files = []
    digest = hashlib.sha256()
    raw_size = database.stat().st_size
    part_size = 1024**3
    with database.open("rb") as source:
        for no, start in enumerate(range(0, raw_size, part_size), 1):
            name = f"{ASSET}-{no:02}.sqlite.gz"
            path = output / name
            rest = min(part_size, raw_size - start)
            with path.open("xb") as raw, gzip.GzipFile(fileobj=raw, filename="", mode="wb",
                                                      compresslevel=5, mtime=0) as archive:
                while rest:
                    chunk = source.read(min(BUFFER, rest))
                    if not chunk:
                        raise EOFError(database)
                    digest.update(chunk)
                    archive.write(chunk)
                    rest -= len(chunk)
            with path.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            files.append({"name": name, "bytes": path.stat().st_size, "sha256": checksum})
            print(name, path.stat().st_size, flush=True)
    result = {"format": FORMAT, "edition": EDITION, "library": description,
              "database": {"name": FILE_NAME, "bytes": raw_size, "sha256": digest.hexdigest()},
              "parts": files}
    (output / MANIFEST_NAME).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("database", type=Path)
    parse.add_argument("output", type=Path)
    args = parse.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    package(args.database, args.output)
