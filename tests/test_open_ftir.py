import numpy as np

from ir_filter.ingest.open_ftir import read_ftir_plastics


def _wide_csv(path, rows):
    """Write the FTIR-Plastics wide layout: 6 metadata columns then (x, y) pairs."""
    ncol = max(len(x) for _, x, _ in rows)
    header = ["IDE", "Polymer", "Technic", "Sample", "BR", "RST"] + ["Data(x)", "Data(y)"] * ncol
    out = [",".join(header)]
    for i, (poly, xs, ys) in enumerate(rows):
        cells = [f"X{i:03d}", poly, "FTIR", "1", "32", "4"]
        for x, y in zip(xs, ys):
            cells += [str(x), str(y)]
        out.append(",".join(cells))
    path.write_text("\n".join(out), encoding="utf-8")


def test_ftir_plastics_merges_two_resolution_files(tmp_path):
    """C4 and C8 hold the same samples; both must pool into one median per polymer."""
    c4 = tmp_path / "c4.csv"
    c8 = tmp_path / "c8.csv"
    _wide_csv(c4, [("PET", [3000.0, 3500.0, 4000.0], [90.0, 60.0, 30.0])])
    _wide_csv(c8, [("PET", [3000.0, 4000.0], [98.0, 98.0])])  # blank-ish, coarser grid
    merged = read_ftir_plastics([c4, c8], "test")[0]
    solo = read_ftir_plastics([c4], "test")[0]
    assert merged.polymer_id == "PET-FTIRPLASTICS"
    assert "2/2 replicates" in merged.source and "1/1 replicates" in solo.source
    # the c8 row is interpolated onto the c4 grid and shifts the median
    assert not np.allclose(merged.absorbance, solo.absorbance)


def test_ftir_plastics_groups_every_polymer(tmp_path):
    csv = tmp_path / "both.csv"
    _wide_csv(csv, [("PET", [3000.0, 4000.0], [90.0, 30.0]),
                    ("PP", [3000.0, 4000.0], [80.0, 20.0]),
                    ("PVC", [3000.0, 4000.0], [70.0, 10.0])])
    out = read_ftir_plastics([csv], "test")
    assert {s.polymer_id for s in out} == {"PET-FTIRPLASTICS", "PP-FTIRPLASTICS", "PVC-FTIRPLASTICS"}