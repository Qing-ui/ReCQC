"""Export the PFN-NMR COCONUT catalog to the ReCQC 2.7 reference-only format."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
import math
from pathlib import Path
import re
import sqlite3
import struct
import zlib

from rdkit import Chem

SCHEMA = """
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE reference (
    mol_id INTEGER PRIMARY KEY, source_id TEXT NOT NULL UNIQUE,
    carbon_count INTEGER NOT NULL, fw REAL, distinct_shifts INTEGER,
    hsqc_available INTEGER NOT NULL, graph BLOB, atoms BLOB
);
"""
SPECTRUM = struct.Struct("<ddd")
HYDROGEN = re.compile(r"(\d+)([a-zA-Z]+)?\[(\d+)\]\s+([-+]?\d*\.?\d+)")


def encode_rows(rows):
    output = []
    coverage = Counter()
    for row_id, ident, count, graph, properties_z, carbon, mask in rows:
        if not ident or not re.fullmatch(r"CNP\d+\.\d+", ident):
            raise ValueError(f"Invalid source ID at row {row_id}")
        number = row_id + 1
        if not graph or not carbon or (mask & 1) == 0:
            output.append((number, ident, count, None, None, 0, graph, None))
            coverage["missing_carbon"] += 1
            continue

        molecule = Chem.Mol(zlib.decompress(graph))
        props = json.loads(zlib.decompress(properties_z))
        try:
            weight = float(props["molecular_weight"])
        except (KeyError, ValueError, TypeError):
            weight = 0.0
        if weight <= 0 or not math.isfinite(weight):
            output.append((number, ident, count, None, None, 0, graph, None))
            coverage["invalid_weight"] += 1
            continue

        shifts = {int(idx): value for idx, value, _ in SPECTRUM.iter_unpack(carbon)}
        hydrogens = {}
        for line in props.get("HydrogenShifts mnova default", "").splitlines():
            match = HYDROGEN.match(line.strip())
            if match:
                value = float(match[4])
                if math.isfinite(value):
                    hydrogens[int(match[3]) - 1] = value

        atoms = []
        hsqc = False
        for atom in molecule.GetAtoms():
            if atom.GetAtomicNum() != 6:
                continue
            i = atom.GetIdx()
            h_indices = [a.GetIdx() for a in atom.GetNeighbors() if a.GetAtomicNum() == 1]
            h_shifts = [hydrogens.get(h) for h in h_indices]
            neighbor_c = [a.GetIdx() for a in atom.GetNeighbors() if a.GetAtomicNum() == 6]
            if any(value is not None for value in h_shifts) and len(h_indices) in (1, 2, 3):
                hsqc = True
            atoms.append((i, h_indices, h_shifts, shifts[i], neighbor_c))

        if len(atoms) != count or len(shifts) != count:
            raise ValueError(f"Inconsistent carbon count for {ident}")
        payload = zlib.compress(json.dumps(atoms, separators=(",", ":")).encode("ascii"), 1)
        output.append((number, ident, count, weight, len(set(shifts.values())), int(hsqc), graph, payload))
        coverage["carbon"] += 1
        coverage["hsqc"] += hsqc
    return output, coverage


def export(catalog, destination, limit, workers):
    manifest = json.loads((catalog / "manifest.json").read_text("utf-8"))
    source = catalog / "catalog.sqlite"
    stage = destination.with_suffix(".building")
    if destination.exists() or stage.exists():
        raise FileExistsError(destination)
    coverage = Counter()
    n = 0
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src, \
            closing(sqlite3.connect(stage)) as dst, ProcessPoolExecutor(max_workers=workers) as pool:
        dst.executescript("PRAGMA journal_mode=DELETE; PRAGMA synchronous=NORMAL;" + SCHEMA)
        cursor = src.execute("""
            SELECT c.row_id,c.source_id,c.carbon_count,c.graph_z,c.properties_z,
                   s.carbon_data,c.default_mask
            FROM compounds c JOIN spectra s ON s.row_id=c.row_id AND s.variant='default'
            ORDER BY c.row_id LIMIT ?
        """, (limit if limit else -1,))
        while True:
            parts = [cursor.fetchmany(1000) for _ in range(workers * 2)]
            parts = [part for part in parts if part]
            if not parts:
                break
            with dst:
                for rows, stats in pool.map(encode_rows, parts):
                    dst.executemany("INSERT INTO reference VALUES (?,?,?,?,?,?,?,?)", rows)
                    coverage.update(stats)
                    n += len(rows)
            if n % (workers * 20000) == 0:
                print(f"{n:,} records exported; {coverage['carbon']:,} carbon spectra", flush=True)
        with dst:
            dst.execute("CREATE INDEX reference_carbon_mass ON reference(carbon_count, fw) WHERE atoms IS NOT NULL")
            dst.execute("CREATE INDEX reference_hsqc ON reference(mol_id) WHERE hsqc_available=1")
            descriptor = {
                "format": "recqc-library-v1", "name": "COCONUT · Mnova default",
                "edition": "coconut-20260704", "source_records": n,
                "carbon_records": coverage["carbon"], "hsqc_records": coverage["hsqc"],
                "missing_carbon": coverage["missing_carbon"], "invalid_weight": coverage["invalid_weight"],
                "source_revision": manifest["revision"],
            }
            dst.execute("INSERT INTO metadata VALUES (?,?)", ("library", json.dumps(descriptor)))
            assert n == sum(coverage[k] for k in ("carbon", "missing_carbon", "invalid_weight"))
            if not limit and n != 738823:
                raise ValueError(f"Unexpected source record count: {n}")
            if dst.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("Failed to validate the exported SQLite library")
    stage.replace(destination)
    print(json.dumps(descriptor, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    export(args.catalog.resolve(strict=True), args.destination.resolve(), args.limit, args.workers)
