"""Installation and read-only access for ReCQC system library assets."""

from contextlib import contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
from urllib.parse import urljoin
from urllib.request import Request, urlopen
from uuid import uuid4

EDITION = "coconut-20260704"
FORMAT = "recqc-library-v1"
ASSET = f"recqc-{EDITION}"
MANIFEST_NAME = ASSET + ".json"
MANIFEST_URL = f"https://github.com/Qing-ui/ReCQC/releases/download/ReCQC2.7/{MANIFEST_NAME}"
FILE_NAME = ASSET + ".sqlite"
BUFFER = 1024 * 1024


class Cancelled(Exception):
    """An installation or search was cancelled."""


def data_dir():
    override = os.environ.get("RECQC_DATA_DIR")
    if override:
        return Path(override).expanduser()
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share")) / "ReCQC"


def installed_path():
    return data_dir() / "system-library" / EDITION / FILE_NAME


@contextmanager
def open_library(path):
    absolute = Path(path).resolve(strict=True)
    db = sqlite3.connect(absolute.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        db.row_factory = sqlite3.Row
        yield db
    finally:
        db.close()


def description(db):
    try:
        row = db.execute("SELECT value FROM metadata WHERE key='library'").fetchone()
        value = json.loads(row[0]) if row else {}
        if value.get("format") != FORMAT or value.get("edition") != EDITION:
            raise ValueError("This is not the COCONUT system library for ReCQC 2.7")
        if not 0 < value["carbon_records"] <= value["source_records"]:
            raise ValueError("The system library has no carbon reference spectra")
        return value
    except (sqlite3.DatabaseError, KeyError, TypeError) as error:
        raise ValueError("Invalid system library. Install the COCONUT library again.") from error


def inspect(path):
    with open_library(path) as db:
        return description(db)


def read_manifest(raw):
    package = json.loads(raw)
    if package.get("format") != FORMAT or package.get("edition") != EDITION:
        raise ValueError("Select the COCONUT manifest for ReCQC 2.7.")
    if package["database"]["name"] != FILE_NAME:
        raise ValueError("Unexpected database file name.")
    parts = package["parts"]
    if not 1 <= len(parts) <= 30:
        raise ValueError("Unexpected number of library parts.")
    for index, part in enumerate(parts, 1):
        if part["name"] != f"{ASSET}-{index:02}.sqlite.gz":
            raise ValueError("Unexpected library part name or order.")
        if not 0 < part["bytes"] < 2 * 1024**3:
            raise ValueError("Invalid library part size.")
    for item in [package["database"], *parts]:
        if not re.fullmatch("[a-f0-9]{64}", item["sha256"]):
            raise ValueError("Invalid library checksum.")
    if not 0 < package["database"]["bytes"] < 30 * 1024**3:
        raise ValueError("Invalid database size.")
    return package


def matches(path, digest, size):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def download_part(cache, part, status, cancelled):
    dest = cache / part["name"]
    if matches(dest, part["sha256"], part["bytes"]):
        return dest
    tmp = dest.with_name(f".{dest.name}.{uuid4().hex}.partial")
    try:
        request = Request(urljoin(MANIFEST_URL, part["name"]), headers={"User-Agent": "ReCQC/2.7"})
        with urlopen(request, timeout=45) as response, tmp.open("xb") as file:
            received = 0
            while chunk := response.read(BUFFER):
                if cancelled():
                    raise Cancelled()
                received += len(chunk)
                if received > part["bytes"]:
                    raise ValueError("Downloaded part is larger than its manifest.")
                file.write(chunk)
                status(f"{received / part['bytes']:.0%} of {part['name']}")
        if not matches(tmp, part["sha256"], part["bytes"]):
            raise ValueError("Downloaded part failed its SHA-256 check. Please retry.")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def install(status=lambda _: None, cancelled=lambda: False, local_manifest=None):
    dest = installed_path()
    if dest.is_file():
        try:
            return dest, inspect(dest)
        except ValueError:
            pass
    if local_manifest is not None:
        package = read_manifest(Path(local_manifest).read_bytes())
    else:
        request = Request(MANIFEST_URL, headers={"User-Agent": "ReCQC/2.7"})
        with urlopen(request, timeout=30) as response:
            package = read_manifest(response.read(256 * 1024))
    cache = dest.parent / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    expected = package["database"]
    if local_manifest is not None:
        files = [Path(local_manifest).parent / part["name"] for part in package["parts"]]
        for path, part in zip(files, package["parts"]):
            status(f"Checking {path.name}")
            if cancelled():
                raise Cancelled()
            if not matches(path, part["sha256"], part["bytes"]):
                raise ValueError(f"Missing or invalid library part: {path.name}")
    else:
        need = expected["bytes"] + sum(part["bytes"] for part in package["parts"]
                                      if not (cache / part["name"]).exists())
        if shutil.disk_usage(dest.parent).free < need:
            raise ValueError(f"The system library needs {need / 1024**3:.1f} GiB of free space.")
        files = [download_part(cache, part, status, cancelled) for part in package["parts"]]
    if shutil.disk_usage(dest.parent).free < expected["bytes"]:
        raise ValueError("There is insufficient space to unpack the system library.")
    staging = dest.with_name(f".{dest.name}.{uuid4().hex}.partial")
    try:
        n = 0
        digest = hashlib.sha256()
        with staging.open("xb") as output:
            for path in files:
                with gzip.open(path, "rb") as part:
                    while chunk := part.read(BUFFER):
                        if cancelled():
                            raise Cancelled()
                        n += len(chunk)
                        if n > expected["bytes"]:
                            raise ValueError("Unpacked database is larger than its manifest.")
                        digest.update(chunk)
                        output.write(chunk)
                        status(f"Installing system library · {n / expected['bytes']:.0%}")
        if n != expected["bytes"] or digest.hexdigest() != expected["sha256"]:
            raise ValueError("The extracted SQLite file failed its SHA-256 check.")
        library = inspect(staging)
        staging.replace(dest)
    finally:
        staging.unlink(missing_ok=True)
    return dest, library
