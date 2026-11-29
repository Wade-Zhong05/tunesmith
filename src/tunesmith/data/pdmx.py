"""Audit and prepare the fixed PDMX v6 release (Zenodo 14648209).

AI attribution: OpenAI Codex, 2026-11-28. See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import shutil
import tarfile
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from ..attributes import program_to_family

RECORD = "14648209"
FILES = {
    "PDMX.csv": (209574867, "10ba2b34f5ae3652109c5a43a9ea4592"),
    "mxl.tar.gz": (1894335797, "49ffd75ecf5489c0be6d41182eb11ff7"),
}


def download(root: Path, name: str) -> Path:
    """Download an official file, then verify Zenodo's size and checksum."""
    size, checksum = FILES[name]
    root.mkdir(parents=True, exist_ok=True)
    dest = root / name
    if not dest.exists():
        temp = root / (name + ".part")
        url = f"https://zenodo.org/api/records/{RECORD}/files/{name}/content"
        started = time.monotonic()
        with urllib.request.urlopen(url, timeout=120) as source, temp.open("wb") as out:
            total, reported = 0, 0
            while block := source.read(1024 * 1024):
                out.write(block)
                total += len(block)
                if total - reported >= 128 * 1024 * 1024:
                    print(f"{name}: {total}/{size} bytes, {time.monotonic()-started:.0f}s", flush=True)
                    reported = total
        dest = temp
    digest = hashlib.md5()
    with dest.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    if dest.stat().st_size != size or digest.hexdigest() != checksum:
        raise ValueError(f"Size/checksum mismatch: {dest}")
    final = root / name
    if dest != final:
        dest.replace(final)
    return final


def selected_rows(csv_path: Path):
    """The authors' rated/deduplicated flags, excluding license conflicts."""
    with csv_path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    def yes(row, key):
        return row.get(key, "").lower() == "true"
    selected = [r for r in rows if yes(r, "subset:rated_deduplicated")
                and not yes(r, "license_conflict") and r.get("mxl", "") not in ("", "NA", "nan")]
    counts = {
        "all": len(rows),
        "rated": sum(yes(r, "subset:rated") for r in rows),
        "deduplicated": sum(yes(r, "subset:deduplicated") for r in rows),
        "rated_deduplicated": sum(yes(r, "subset:rated_deduplicated") for r in rows),
        "no_conflict_selected": len(selected),
    }
    return selected, counts


def extract_selected(archive: Path, root: Path, rows: list[dict]) -> dict:
    """Copy only explicitly selected regular members; never use extractall."""
    wanted = {r["mxl"].removeprefix("./") for r in rows}
    found, written, nbytes = set(), 0, 0
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            name = member.name.removeprefix("./")
            if name not in wanted or not member.isfile():
                continue
            dest = (root / name).resolve()
            if not dest.is_relative_to(root.resolve()):
                raise ValueError("Unsafe archive path")
            found.add(name)
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out)
                written += 1
            nbytes += dest.stat().st_size
    return {"found": len(found), "missing": len(wanted-found), "written": written, "bytes": nbytes}


def score_xml(path: Path):
    with zipfile.ZipFile(path) as z:
        container = ET.fromstring(z.read("META-INF/container.xml"))
        refs = [e.attrib.get("full-path") for e in container.iter() if e.tag.endswith("rootfile")]
        if not refs or not refs[0] or refs[0].startswith("/") or ".." in Path(refs[0]).parts:
            raise ValueError("Invalid MusicXML container")
        if z.getinfo(refs[0]).file_size > 64 * 1024 * 1024:
            raise ValueError("Oversized score")
        root = ET.fromstring(z.read(refs[0]))
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    return root


def xml_info(path: Path) -> dict:
    root = score_xml(path)
    meters = sorted({f"{e.findtext('beats')}/{e.findtext('beat-type')}"
                     for e in root.findall(".//time") if e.findtext("beats") and e.findtext("beat-type")})
    keys = sorted({f"{e.findtext('fifths')}:{e.findtext('mode') or 'unspecified'}"
                   for e in root.findall(".//key") if e.findtext("fifths") is not None})
    tempos = []
    for node in root.findall(".//sound"):
        try:
            value = float(node.attrib.get("tempo", "0"))
        except ValueError:
            continue
        if value > 0:
            tempos.append(value)
    # A written metronome without a playback tempo still counts as an explicit marking.
    has_tempo = bool(tempos or root.findall(".//metronome/per-minute"))
    programs, drums = [], False
    for node in root.findall(".//midi-instrument"):
        drums |= node.findtext("midi-channel") == "10" or node.find("midi-unpitched") is not None
        try:
            programs.append(int(node.findtext("midi-program", "1"))-1)
        except ValueError:
            pass
    drums |= root.find(".//unpitched") is not None
    return {"meters": meters, "keys": keys, "has_tempo": has_tempo,
            "tempos": tempos, "drums": drums, "programs": programs}


def audit(root: Path, out: Path, fetch: bool = False) -> dict:
    if fetch:
        download(root, "PDMX.csv")
    rows, counts = selected_rows(root / "PDMX.csv")
    out.mkdir(parents=True, exist_ok=True)
    if fetch:
        archive = download(root, "mxl.tar.gz")
        counts["extraction"] = extract_selected(archive, root, rows)
    distributions = {key: collections.Counter() for key in ("meters", "keys", "families", "genres", "licenses")}
    examples, failures = [], collections.Counter()
    tempo, drums = 0, 0
    for row in rows:
        distributions["licenses"][row["license"]] += 1
        distributions["genres"].update(set(row["genres"].split("-")))
        try:
            info = xml_info(root / row["mxl"].removeprefix("./"))
        except Exception as exc:
            failures[type(exc).__name__] += 1
            continue
        tempo += info["has_tempo"]
        drums += info["drums"]
        for key in ("meters", "keys"):
            distributions[key].update(info[key] or ["missing"])
        distributions["families"].update({program_to_family(p) or "unknown" for p in info["programs"]})
        examples.append({**row, "score_info": info})
    result = {"record": RECORD, "counts": counts, "xml_readable": len(examples),
              "xml_failures": dict(failures), "explicit_tempo": tempo, "drum_scores": drums,
              "distributions": {k: dict(v.most_common()) for k, v in distributions.items()},
              "window_upper_bounds": {mode: sum(min(cap, int(float(r["song_length.bars"]))//8) for r in rows)
                                      for mode, cap in (("melody", 4), ("ensemble", 6))},
              "note_count_before_reduction": sum(int(r["n_notes"]) for r in rows),
              "token_estimate_note": "PDMX n_tokens uses a different representation; measure REMI after a conversion pilot."}
    (out / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (out / "scores.jsonl").open("w", encoding="utf-8") as dest:
        for row in examples:
            dest.write(json.dumps(row) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("data/raw/pdmx/record-14648209"))
    ap.add_argument("--out", type=Path, default=Path("outputs/pdmx_audit"))
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args(argv)
    audit(args.root, args.out, args.download)


if __name__ == "__main__":
    main()
