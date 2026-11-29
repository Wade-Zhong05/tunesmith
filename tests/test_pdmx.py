"""PDMX subset selection, archive safety, and score metadata tests.

AI attribution: OpenAI Codex, 2026-11-28. See ATTRIBUTION.md.
"""

import csv
import io
import tarfile
import zipfile

import pytest

from tunesmith.data.pdmx import extract_selected, selected_rows, xml_info


def make_mxl(path, text):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("META-INF/container.xml", '<container><rootfiles><rootfile full-path="score.xml"/></rootfiles></container>')
        z.writestr("score.xml", text)


def test_subset_excludes_conflicts_and_missing_musicxml(tmp_path):
    fields = ["subset:rated", "subset:deduplicated", "subset:rated_deduplicated", "license_conflict", "mxl"]
    rows = [("True", "True", "True", "False", "./mxl/a.mxl"),
            ("True", "True", "True", "True", "./mxl/b.mxl"),
            ("True", "False", "False", "False", "./mxl/c.mxl"),
            ("True", "True", "True", "False", "NA")]
    path = tmp_path / "data.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)
    chosen, counts = selected_rows(path)
    assert [r["mxl"] for r in chosen] == ["./mxl/a.mxl"]
    assert counts["all"] == 4 and counts["rated_deduplicated"] == 3


def test_selective_extraction_ignores_other_scores_and_links(tmp_path):
    archive = tmp_path / "scores.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in ("mxl/a.mxl", "mxl/b.mxl"):
            member = tarfile.TarInfo(name)
            member.size = 3
            tar.addfile(member, io.BytesIO(b"abc"))
        link = tarfile.TarInfo("mxl/c.mxl")
        link.type, link.linkname = tarfile.SYMTYPE, "../../outside"
        tar.addfile(link)
    root = tmp_path / "selected"
    stats = extract_selected(archive, root, [{"mxl": "./mxl/a.mxl"}, {"mxl": "./mxl/c.mxl"}])
    assert stats["found"] == 1 and stats["missing"] == 1
    assert (root / "mxl/a.mxl").read_bytes() == b"abc"
    assert not (root / "mxl/b.mxl").exists()


def test_extraction_refuses_parent_traversal(tmp_path):
    archive = tmp_path / "unsafe.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        member = tarfile.TarInfo("../outside")
        member.size = 1
        tar.addfile(member, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="Unsafe"):
        extract_selected(archive, tmp_path / "root", [{"mxl": "../outside"}])


def test_xml_audit_explicit_markings_and_drums(tmp_path):
    path = tmp_path / "score.mxl"
    make_mxl(path, '''<score-partwise xmlns="http://www.musicxml.org/ns/musicxml">
      <part-list><score-part id="P1"><midi-instrument id="I1"><midi-channel>10</midi-channel>
      <midi-program>41</midi-program></midi-instrument></score-part></part-list>
      <part id="P1"><measure><attributes><key><fifths>-3</fifths><mode>minor</mode></key>
      <time><beats>6</beats><beat-type>8</beat-type></time></attributes>
      <direction><sound tempo="72"/></direction></measure></part></score-partwise>''')
    info = xml_info(path)
    assert info == {"meters": ["6/8"], "keys": ["-3:minor"], "has_tempo": True,
                    "tempos": [72.0], "drums": True, "programs": [40]}


def test_xml_audit_missing_values_stay_missing(tmp_path):
    path = tmp_path / "empty.mxl"
    make_mxl(path, "<score-partwise/>")
    info = xml_info(path)
    assert not info["has_tempo"] and not info["keys"] and not info["meters"]
