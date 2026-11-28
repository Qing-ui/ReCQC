"""Adapt system spectra to the original 2.6 matching and result tables."""

from contextlib import closing
import gc
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import zlib

from rdkit import Chem

from CarbonScoreProcess import CarbonScorer, GreedyMatcher, RobustMoleculeScorer
from CarbonScorerResult import CarbonResultVisualizer
from CombineScorerResult import CombinedScorer, CombinedScorerGUI
from HSQCScoreProcess import CarbonCoordinateExtractor, MoleculeScoreCalculator, UserPointMatcher
from HSQCScorerResult import CHMatchVisualizer
from PROCESSSDFFILES import SDFBatchProcessor
from system_library import Cancelled, description, open_library

DISPLAY_LIMIT = 20


def candidate_filter(mode, config):
    has_carbon = "atoms IS NOT NULL"
    if mode == "hsqc":
        return "hsqc_available=1", ()
    if mode == "joint":
        has_carbon += " AND hsqc_available=1"
    values = config["c_data"]
    peak_count = sum(map(len, values.values())) if isinstance(values, dict) else len(values)
    count_field = "distinct_shifts" if config["C_merge"] == "Y" else "carbon_count"
    return (f"{has_carbon} AND carbon_count BETWEEN ? AND ? AND fw BETWEEN ? AND ? "
            f"AND {count_field} <= ?", (*config["c_range"], *config["fw_range"], peak_count))


def materialize(db_path, rows):
    """Write the same tables the 2.6 SDF reader supplies, with source atom indices."""
    SDFBatchProcessor(str(db_path))
    with closing(sqlite3.connect(db_path)) as db, db:
        molecules = []
        carbons = []
        for mol_id, identifier, carbon_count, fw, payload, graph in rows:
            block = Chem.MolToMolBlock(Chem.Mol(zlib.decompress(graph))) if graph else None
            molecules.append((mol_id, "COCONUT · Mnova default", identifier, carbon_count, fw, block))
            for i, hydrogen_ids, shifts, carbon_shift, neighbors in json.loads(zlib.decompress(payload)):
                carbons.append((mol_id, i, len(hydrogen_ids), json.dumps(hydrogen_ids), json.dumps(shifts),
                                carbon_shift, json.dumps(neighbors)))
        db.executemany("""INSERT INTO molecules(mol_id,source_file,name,carbon_count,fw,mol_block)
                          VALUES (?,?,?,?,?,?)""", molecules)
        db.executemany("""INSERT INTO carbons(mol_id,c_index,h_count,h_indices,h_shifts,c_shift,
                                             connected_carbon) VALUES (?,?,?,?,?,?,?)""", carbons)


class SDFImport(SDFBatchProcessor):
    """Read Unicode paths with Python while keeping the 2.6 record importer."""

    def process_files(self, file_paths):
        report = {"total": 0, "accepted": 0, "rejected": 0, "errors": []}
        with closing(sqlite3.connect(self.output_db)) as conn, conn:
            for path in file_paths:
                try:
                    with Path(path).open("rb") as source:
                        for number, mol in enumerate(Chem.ForwardSDMolSupplier(source), 1):
                            report["total"] += 1
                            conn.execute("SAVEPOINT one_molecule")
                            try:
                                if mol is None:
                                    raise ValueError("RDKit parsing failed")
                                self._process_molecule(mol, conn, path)
                            except Exception as error:
                                conn.execute("ROLLBACK TO one_molecule")
                                self._record_rejection(report, path, number, str(error))
                            else:
                                report["accepted"] += 1
                            finally:
                                conn.execute("RELEASE one_molecule")
                except OSError as error:
                    report["errors"].append({"source_file":path, "record":None, "reason":str(error)})
        return report


def apply_legacy(mode, config, db_path):
    """Run the published 2.6 matching, thresholds, environment and combination."""
    if mode != "hsqc":
        if mode == "joint":
            score_mode = config["carbon_score_mode"]
            thresholds = config.get("carbon_global_thresholds", (0.5, 2.0))
            ranges = config.get("carbon_fine_ranges")
            depth, own, environment = config["env_params"]
        else:
            score_mode = config["score_mode"]
            thresholds = config.get("global_thresholds", (0.5, 2.0))
            ranges = config.get("fine_ranges")
            depth, own, environment = config["env_level"], config["self_weight"], config["env_weight"]
        matcher = GreedyMatcher(str(db_path), config["c_data"], config["c_range"], config["fw_range"],
                                config["c_mode"], config["C_merge"])
        if score_mode == "global":
            matcher.match_green_threshold, matcher.match_yellow_threshold = thresholds
        else:
            matcher.match_fine_ranges = ranges
        # Batches bound the cache, and a single worker avoids thread contention.
        matcher.run(max_workers=1)
        carbon = CarbonScorer(str(db_path))
        carbon.create_results_table()
        carbon.process_scoring(mode=score_mode, global_thresholds=thresholds, fine_ranges=ranges)
        molecular = RobustMoleculeScorer(str(db_path))
        molecular.create_result_table()
        molecular.process_molecules(self_weight=own, env_weight=environment, env_level=depth)
    if mode != "carbon":
        c_tol, h_tol = config["ch_tolerances"] if mode == "joint" else config["tolerances"]
        CarbonCoordinateExtractor(str(db_path)).process_all()
        UserPointMatcher(db_path=str(db_path), user_points=config["ch_data"], mode=config["ch_mode"],
                         CH_merge=config["CH_merge"], c_tolerance=c_tol, h_tolerance=h_tol).process()
        MoleculeScoreCalculator(str(db_path), c_tol, h_tol).process_all()
    if mode == "joint":
        CombinedScorer(str(db_path), *config["final_weights"]).process()


def ranking(db_path, mode, limit=DISPLAY_LIMIT):
    options = {
        "carbon": ("molecule_scores", "final_score"),
        "hsqc": ("molecule_ch_scores", "score"),
        "joint": ("combined_scores", "combined_score"),
    }
    table, score = options[mode]
    with closing(sqlite3.connect(db_path)) as db:
        top = db.execute(f"""SELECT s.{score}, m.carbon_count, m.mol_id FROM {table} s
                             JOIN molecules m USING(mol_id)
                             ORDER BY s.{score} DESC, m.carbon_count DESC, m.mol_id
                             LIMIT ?""", (limit,)).fetchall()
        count = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    return top, count


def score_system(path, mode, config, output_path, progress=lambda *_: None, cancelled=lambda: False,
                 batch_size=1200):
    """Score all eligible references in bounded batches and retain full top-hit evidence."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    output = Path(output_path)
    predicate, parameters = candidate_filter(mode, config)
    highest = []
    scanned = 0
    scored = 0
    with open_library(path) as library:
        meta = description(library)
        total = library.execute(f"SELECT COUNT(*) FROM reference WHERE {predicate}", parameters).fetchone()[0]
        cursor = library.execute(f"""SELECT mol_id,source_id,carbon_count,fw,atoms,NULL
                                      FROM reference WHERE {predicate} ORDER BY mol_id""", parameters)
        progress(0, total)
        with TemporaryDirectory(prefix="recqc-batch-", dir=output.parent) as folder:
            batch_db = Path(folder) / "batch.sqlite"
            try:
                while rows := cursor.fetchmany(batch_size):
                    if cancelled():
                        raise Cancelled()
                    materialize(batch_db, rows)
                    apply_legacy(mode, config, batch_db)
                    hits, count = ranking(batch_db, mode)
                    highest = sorted((*highest, *hits), key=lambda hit: (-hit[0], -hit[1], hit[2]))[:DISPLAY_LIMIT]
                    scanned += len(rows)
                    scored += count
                    progress(scanned, total)
            finally:
                # Legacy Connection contexts commit and leave their handles to GC.
                # Reclaim them before Windows releases the temporary SQLite file.
                gc.collect()
        if cancelled():
            raise Cancelled()
        if not highest:
            raise ValueError("No system-library references satisfied the selected settings.")
        ids = [row[2] for row in highest]
        parameters = ", ".join("?" for _ in ids)
        winners = library.execute(f"""SELECT mol_id,source_id,carbon_count,fw,atoms,graph
                                      FROM reference WHERE mol_id IN ({parameters}) ORDER BY mol_id""", ids)
        materialize(output, winners)
    apply_legacy(mode, config, output)
    final, _ = ranking(output, mode)
    if final != highest:
        raise RuntimeError("The result database did not reproduce the ranked reference spectra.")
    return {"source": "system_library", "version": "2.7", "library": meta,
            "eligible": total, "scored": scored, "displayed": len(final)}


class JointPlots(CombinedScorerGUI):
    """Use the 2.6 plotting implementation with already prepared results."""

    def __init__(self, path, config, results):
        self.db_path = str(path)
        self.ch_data = config["ch_data"]
        self.c_tol, self.h_tol = config["ch_tolerances"]
        self.results = results

    def _get_combined_results(self, top_n=DISPLAY_LIMIT):
        return self.results[:top_n]


def result_rows(path, mode):
    """Return identical tuple shapes from the 2.6 result tables."""
    key = {"carbon": ("molecule_scores", "s.final_score",
                      "(SELECT AVG(score) FROM carbon_scores WHERE mol_id=m.mol_id)"),
           "hsqc": ("molecule_ch_scores", "s.score", "s.matched_points,s.total_points"),
           "joint": ("combined_scores", "s.combined_score", "s.c_score,s.ch_score")}
    table, score, details = key[mode]
    with closing(sqlite3.connect(path)) as db:
        return db.execute(f"""SELECT m.mol_id,m.name,m.source_file,{score},{details}
                             FROM {table} s JOIN molecules m USING(mol_id)
                             ORDER BY {score} DESC,m.carbon_count DESC,m.mol_id
                             LIMIT ?""", (DISPLAY_LIMIT,)).fetchall()


def run_analysis(mode, config, output_dir, system_path=None, progress=lambda *_: None,
                 cancelled=lambda: False):
    """Share 2.6 plotting for imported SDF and the installed reference source."""
    output_dir = Path(output_dir)
    db_path = output_dir / "chem_data.db"
    if system_path is not None:
        report = score_system(system_path, mode, config, db_path, progress, cancelled)
    else:
        report = SDFImport.process_files_atomically(list(config["sdf_files"]), str(db_path))
        apply_legacy(mode, config, db_path)
    results = result_rows(db_path, mode)
    if not results:
        raise ValueError("No candidates satisfied the selected filters and input data.")
    if mode == "joint":
        JointPlots(db_path, config, results)._generate_plots(output_dir=str(output_dir))
    elif mode == "carbon":
        CarbonResultVisualizer(str(db_path), results).generate_plots(output_dir=str(output_dir))
    else:
        CHMatchVisualizer(str(db_path), results, mode=config["ch_mode"]).generate_plots(output_dir=str(output_dir))
    (output_dir / "import_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    return str(db_path), results, str(output_dir)
