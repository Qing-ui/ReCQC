"""Compare the ReCQC 2.7 system-library adapter with the published SDF workflow."""

from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ReCQC27Tests(unittest.TestCase):
    def test_system_library_same_scores_order_and_evidence(self):
        env = dict(os.environ, MPLBACKEND="Agg")
        env["PYTHONPATH"] = os.pathsep.join(str(ROOT / "apps" / name) for name in ("recqc-2.6", "recqc-2.7"))
        with tempfile.TemporaryDirectory(dir=ROOT) as work:
            result = subprocess.run([sys.executable, __file__, work], env=env, cwd=work,
                                    capture_output=True, text=True, encoding="utf-8",
                                    errors="replace", timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout[-4000:] + "\n" + result.stderr[-4000:])


def worker(work):
    from contextlib import closing
    import json
    import sqlite3
    import zlib

    from rdkit import Chem
    from rdkit.Chem import Descriptors

    from CarbonScorerResult import CarbonOnlyScorerGUI
    from CombineScorerResult import CombinedScorerGUI
    from HSQCScorerResult import CHOnlyScorerGUI
    from export_library import SCHEMA
    from package_library import package
    from system_library import EDITION, FILE_NAME, FORMAT, MANIFEST_NAME, inspect, install
    from system_search import result_rows, score_system

    molecules = ("CCCO", "CCCCO", "CCOCC", "CCCCCO", "CC(C)CO", "CCC(=O)C")
    lib_path = work / FILE_NAME
    sdf_path = work / "input.sdf"
    atom_rows = []
    with closing(sqlite3.connect(lib_path)) as db, db:
        db.executescript(SCHEMA)
        writer = Chem.SDWriter(str(sdf_path))
        for mol_id, smiles in enumerate(molecules * 5, 1):
            molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
            source_id = f"CNP{mol_id:07}.0"
            molecule.SetProp("ID", source_id)
            weight = Descriptors.MolWt(molecule)
            molecule.SetProp("FW", str(weight))
            c_props = []
            h_props = []
            atoms = []
            for atom in molecule.GetAtoms():
                if atom.GetAtomicNum() != 6:
                    continue
                idx = atom.GetIdx()
                h_indices = [n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() == 1]
                h_shifts = [round(1.0 + (h % 4) * 0.13, 2) for h in h_indices]
                shift = 10.0 + (idx % 3) * 12.0
                ns = [n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() == 6]
                c_props.append(f"{idx+1}[{idx+1}] {shift}")
                h_props.extend(f"{idx+1}[{h+1}] {s}" for h, s in zip(h_indices, h_shifts))
                atoms.append((idx, h_indices, h_shifts, shift, ns))
            molecule.SetProp("Predicted 13C shifts", "\n".join(c_props))
            molecule.SetProp("HydrogenShifts", "\n".join(h_props))
            writer.write(molecule)
            atom_rows.append((mol_id, source_id, len(atoms), weight, len({r[3] for r in atoms}), 1,
                              zlib.compress(molecule.ToBinary()),
                              zlib.compress(json.dumps(atoms).encode())))
        writer.close()
        db.executemany("INSERT INTO reference VALUES (?,?,?,?,?,?,?,?)", atom_rows)
        db.execute("INSERT INTO metadata VALUES (?,?)", ("library", json.dumps({
            "format": FORMAT, "edition": EDITION, "name": "COCONUT test",
            "source_records": len(atom_rows), "carbon_records": len(atom_rows), "hsqc_records": len(atom_rows),
        })))
    package(lib_path, work)
    os.environ["RECQC_DATA_DIR"] = str(work / "installed")
    installed, description = install(local_manifest=work/MANIFEST_NAME)
    assert installed.read_bytes() == lib_path.read_bytes()
    assert inspect(installed) == description

    c_query = {0:[34.],1:[20.,34.],2:[10.,22.,34.],3:[10.,22.,34.]}
    ch_points = [[10.,1.0],[22.,1.13],[34.,1.26],[10.,1.39],[34.,1.4]]
    ch_query = {
        1:{"All_type":ch_points},
        2:{"type13":ch_points,"type2":ch_points},
        3:{"type1":ch_points,"type2":ch_points,"type3":ch_points},
    }
    carbon = {"C_merge":"N","c_mode":"typed","c_data":c_query,"c_range":(1,18),"fw_range":(0,300)}
    thresholds=(1.,3.)
    ranges=[((0.,18.),.5,3.),((18.,150.),1.,3.)]
    cases = [
        ("carbon", dict(carbon, score_mode="global", global_thresholds=thresholds,
                        env_level=2, self_weight=.7, env_weight=.3)),
        ("carbon", dict(carbon, c_mode="untyped", c_data=[10.,22.,34.,41.], C_merge="Y",
                        score_mode="fine", fine_ranges=ranges,
                        env_level=1, self_weight=.7, env_weight=.3)),
    ]
    for mode in (1,2,3):
        cases.append(("hsqc", {"ch_mode":mode,"ch_data":ch_query[mode],"tolerances":(1.,.2),
                              "CH_merge":"Y" if mode==3 else "N"}))
        cases.append(("joint",dict(carbon, carbon_score_mode="global",carbon_global_thresholds=thresholds,
                                    env_params=(2,.7,.3),ch_mode=mode,ch_data=ch_query[mode],
                                    ch_tolerances=(1.,.2),CH_merge="Y" if mode==2 else "N",
                                    final_weights=(.7,.3))))

    evidence = {
        "carbon": {"greedy_matches":"mol_id,user_shift,db_c_index,db_shift,type_matched",
                   "carbon_scores":"mol_id,c_index,db_shift,user_shift,score,color",
                   "molecule_scores":"mol_id,final_score"},
        "hsqc": {"user_matches":"mol_id,c_index,db_point,user_point,distance,h_type",
                 "molecule_ch_scores":"mol_id,score,matched_points,total_points"},
        "joint": {"carbon_scores":"mol_id,c_index,db_shift,user_shift,score,color",
                  "user_matches":"mol_id,c_index,db_point,user_point,distance,h_type",
                  "combined_scores":"mol_id,c_score,ch_score,combined_score"},
    }

    def scientific(rows):
        return [(a, b, *values) for a, b, _, *values in rows]

    for number,(mode,settings) in enumerate(cases):
        factory={"carbon":CarbonOnlyScorerGUI,"hsqc":CHOnlyScorerGUI,"joint":CombinedScorerGUI}[mode]
        old=work/f"baseline-{number}.db"
        fresh=work/f"system-{number}.db"
        original=factory(sdf_files=[str(sdf_path)],db_path=str(old),**settings)
        expected=scientific(original.execute())
        updates=[]
        score_system(installed, mode, settings, fresh,
                     progress=lambda done,total:updates.append((done,total)),batch_size=4)
        actual=scientific(result_rows(fresh,mode))
        assert expected == actual, (mode,number,expected,actual)
        assert updates[0][0]==0 and updates[-1][0]==updates[-1][1] and len(updates)>2
        qual=[r[0] for r in actual]
        marks=",".join("?" for _ in qual)
        for table,columns in evidence[mode].items():
            sql=f"SELECT {columns} FROM {table} WHERE mol_id IN ({marks}) ORDER BY {columns}"
            with closing(sqlite3.connect(old)) as a, closing(sqlite3.connect(fresh)) as b:
                assert a.execute(sql,qual).fetchall()==b.execute(sql,qual).fetchall(), (number,table)

    # Joint results retain unmatched reference carbons with no query shift.
    mol_id, name, *_ = actual[0]
    with closing(sqlite3.connect(fresh)) as db:
        db.execute("UPDATE carbon_scores SET user_shift=NULL WHERE mol_id=?", (mol_id,))
        molecule = original._get_molecule(db, mol_id)
        original._generate_c_score_plots(db, molecule, mol_id, name, str(work))
    assert (work / f"mol_{mol_id}_c_user_shifts.png").stat().st_size > 0


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
