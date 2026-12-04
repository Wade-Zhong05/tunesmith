"""Reliability and speed of the tunesmith app on the machine it runs on.

Drives the real web app in-process (FastAPI TestClient), so every request goes through
input validation, parsing, generation, MIDI and WAV writing and the JSON response, as it
does in the browser. It measures:

1. start-up: imports, model initialisation and the first parse;
2. every model in the app's picker: model loading, then six typical requests each with
   one and with two versions (the page's default);
3. edge cases: empty, very long, unrelated, non-English and contradictory text, lyrics,
   too many instruments, 32 bars, invalid model names;
4. the worst case: four versions on the largest model of each mode;
5. three concurrent requests;
6. peak memory of the process.

    pixi run benchmark                  # writes outputs/benchmark/<machine>/
    pixi run benchmark --quick          # default models only, one version
    pixi run -e cuda benchmark          # the same on a GPU

AI attribution: written with Claude Code (Claude Opus 5.5), 2026-11-30. See ATTRIBUTION.md.
"""

from __future__ import annotations

import time

T_START = time.perf_counter()

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import statistics  # noqa: E402
import threading  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Optional  # noqa: E402

import psutil  # noqa: E402
import torch  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from tunesmith.app.server import create_app  # noqa: E402
from tunesmith.paths import ROOT, load_yaml  # noqa: E402

T_IMPORTS = time.perf_counter() - T_START

PROMPTS = {
    "melody": [
        "a gentle piano waltz in A minor, slow and a little sad",
        "an epic brass theme at 140 bpm",
        "a playful flute tune in D major",
        "a dreamy synth melody, ambient, very slow",
        "a fast violin jig in 6/8",
        "a calm acoustic guitar melody in E major",
    ],
    "ensemble": [
        "an upbeat pop song with piano, electric guitar and bass, with drums",
        "a calm piece for strings and harp in G major, no drums",
        "a jazz groove with electric piano, sax and bass, with drums",
        "a gentle folk tune for acoustic guitar and flute",
        "an epic orchestral theme with brass, strings and choir, with drums",
        "a dark electronic track with synth lead, synth pad and bass, with drums",
    ],
}

# (name, request body, expected HTTP status or None for "any 2xx")
EDGE_CASES: list[tuple[str, dict[str, Any], Optional[int]]] = [
    ("empty text", {"text": "", "mode": "melody"}, None),
    ("500 characters", {"text": ("a slow piano piece in C major with a calm mood " * 11)[:500], "mode": "melody"}, None),
    ("over the 500-character limit", {"text": "piano " * 101, "mode": "melody"}, 422),
    ("unrelated text", {"text": "what is the weather tomorrow in Durham", "mode": "melody"}, None),
    # "a quiet piano piece" in Chinese, written as escapes to keep this file ASCII
    ("non-English text", {"text": "\u4e00\u9996\u5b89\u9759\u7684\u94a2\u7434\u66f2", "mode": "melody"}, None),
    ("contradictory request", {"text": "a very fast and very slow piano piece in C major and A minor", "mode": "melody"}, None),
    ("lyrics request", {"text": "a pop song with lyrics about summer", "mode": "melody"}, None),
    ("lyrics mode", {"text": "a pop song", "mode": "lyrics"}, 400),
    ("six instruments", {"text": "piano, guitar, bass, violin, flute and trumpet with drums", "mode": "ensemble"}, None),
    ("32 bars", {"text": "a long calm piano melody, 32 bars", "mode": "melody"}, None),
    ("unknown model", {"text": "a piano tune", "mode": "melody", "model": "nobody"}, 400),
    ("malformed model name", {"text": "a piano tune", "mode": "melody", "model": "../x"}, 422),
    ("too many versions", {"text": "a piano tune", "mode": "melody", "n": 9}, 422),
]


class PeakMemory:
    """Samples the resident memory of this process every 0.2 s."""

    def __init__(self) -> None:
        self.proc, self.peak, self._stop = psutil.Process(), 0, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.2)

    def __enter__(self) -> "PeakMemory":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()


def cpu_name() -> str:
    if platform.system() == "Linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    if platform.system() == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def machine_info(device: str) -> dict[str, Any]:
    info = {"os": f"{platform.system()} {platform.release()}", "python": platform.python_version(),
            "torch": torch.__version__, "cpu": cpu_name(), "logical_cores": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1), "device": device}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def stats(values: list[float]) -> dict[str, Optional[float]]:
    if not values:
        return {"n": 0, "median": None, "p90": None, "max": None}
    s = sorted(values)
    return {"n": len(s), "median": round(statistics.median(s), 2),
            "p90": round(s[min(len(s) - 1, int(round(0.9 * (len(s) - 1))))], 2), "max": round(s[-1], 2)}


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default="configs/app.yaml")
    ap.add_argument("--device", default=None, help="override the app's device (auto | cpu | cuda)")
    ap.add_argument("--quick", action="store_true", help="default models only, one version per request")
    ap.add_argument("--tag", default=None, help="name of the output folder (default: host name and device)")
    ap.add_argument("--out-root", default="outputs/benchmark")
    args = ap.parse_args(argv)

    cfg = load_yaml(args.config)
    if args.device:
        cfg["device"] = args.device
    cfg["rate_limit_per_minute"] = 10_000
    cfg["output_dir"] = str(Path(args.out_root) / "_pieces")
    rows: list[dict[str, Any]] = []

    def call(client: TestClient, kind: str, body: dict[str, Any], expect: Optional[int] = None, **extra) -> dict:
        t0 = time.perf_counter()
        r = client.post("/api/generate", json=body)
        wall = time.perf_counter() - t0
        ok = (200 <= r.status_code < 300) if expect is None else r.status_code == expect
        res = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        timings = res.get("timings", {}) if r.status_code == 200 else {}
        pieces = res.get("pieces", []) if r.status_code == 200 else []
        text = body.get("text", "")
        text = text[:60] if text.isascii() else "(non-English text)"  # keep the result files English
        row = {"kind": kind, "mode": body.get("mode", "melody"), "model": body.get("model") or "default",
               "n": body.get("n", 1), "text": text, "status": r.status_code, "ok": ok,
               "wall_s": round(wall, 3), "parse_s": timings.get("parse_s"), "generate_s": timings.get("generate_s"),
               "bars": ";".join(str(p["metrics"].get("bars")) for p in pieces),
               "notes": ";".join(str(len(p["notes"]["notes"])) for p in pieces),
               "detail": "" if r.status_code == 200 else str(res.get("detail", r.text))[:120], **extra}
        rows.append(row)
        flag = "ok " if ok else "FAIL"
        print(f"  [{flag}] {kind:10s} {row['mode']:8s} {row['model']:9s} n={row['n']} {r.status_code} "
              f"{wall:6.1f}s  {row['text'][:48]}", flush=True)
        return row

    with PeakMemory() as mem:
        t0 = time.perf_counter()
        app = create_app(cfg)
        with TestClient(app) as client:
            health = client.get("/api/health").json()
            t_init = time.perf_counter() - t0
            device = health.get("device", "cpu")
            t0 = time.perf_counter()
            client.post("/api/parse", json={"text": "a short piano piece in C major"})
            t_first_parse = time.perf_counter() - t0
            options = client.get("/api/options").json()
            print(f"imports {T_IMPORTS:.1f}s, app init {t_init:.1f}s, first parse {t_first_parse:.1f}s on {device}",
                  flush=True)

            loads: dict[str, Any] = {}
            skipped: list[dict[str, str]] = []
            for mode in ("melody", "ensemble"):
                for m in options["models"][mode]:
                    if not m["available"]:
                        skipped.append({"mode": mode, "model": m["id"], "reason": m["reason"]})
                        continue
                    if args.quick and not m["default"]:
                        continue
                    print(f"{mode} / {m['name']}", flush=True)
                    # The first request loads the model: time it on its own with a one-version request.
                    first = call(client, "load", {"text": PROMPTS[mode][0], "mode": mode, "model": m["id"],
                                                  "n": 1, "seed": 0})
                    loads[f"{mode}/{m['id']}"] = first["wall_s"]
                    for n in ((1,) if args.quick else (1, 2)):
                        for i, text in enumerate(PROMPTS[mode]):
                            call(client, "typical", {"text": text, "mode": mode, "model": m["id"], "n": n,
                                                     "seed": i})

            print("edge cases", flush=True)
            for name, body, expect in EDGE_CASES:
                call(client, "edge", {"n": 1, "seed": 0, **body}, expect, case=name)
            for m in skipped:
                call(client, "edge", {"text": "a piano tune", "mode": m["mode"], "model": m["model"], "n": 1},
                     400, case=f"{m['model']}: {m['reason']}")

            print("worst case: four versions on the largest available model", flush=True)
            for mode, order in (("melody", ["cantabile", "sketch", "echo"]), ("ensemble", ["grand", "chamber", "garage"])):
                avail = {m["id"] for m in options["models"][mode] if m["available"]}
                model = next((m for m in order if m in avail), None)
                if model and not (args.quick and mode == "melody"):
                    body = {"text": PROMPTS[mode][0], "mode": mode, "model": model, "n": 4, "seed": 0}
                    if mode == "melody":
                        body["text"] = "a long calm piano melody, 32 bars"
                    call(client, "worst", body)

            print("three concurrent requests", flush=True)
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures = [pool.submit(call, client, "concurrent", {"text": PROMPTS["melody"][i], "mode": "melody",
                                                                    "n": 1, "seed": i}) for i in range(3)]
                [f.result() for f in futures]
            t_concurrent = time.perf_counter() - t0

    tag = args.tag or f"{platform.node()}-{device}".lower()
    out = Path(args.out_root) / tag
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "requests.csv", "w", newline="", encoding="utf-8") as f:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    per_model = {}
    for key in sorted({(r["mode"], r["model"]) for r in rows if r["kind"] == "typical"}):
        sel = [r for r in rows if r["kind"] == "typical" and (r["mode"], r["model"]) == key]
        per_model[f"{key[0]}/{key[1]}"] = {
            "load_s": loads.get(f"{key[0]}/{key[1]}"),
            "ok": sum(r["ok"] for r in sel), "requests": len(sel),
            **{f"n{n}": stats([r["wall_s"] for r in sel if r["n"] == n and r["ok"]]) for n in (1, 2)}}
    summary = {
        "machine": machine_info(device), "startup_s": {"imports": round(T_IMPORTS, 2), "app_init": round(t_init, 2),
                                                        "first_parse": round(t_first_parse, 2)},
        "parser": health.get("parser"), "models": per_model, "skipped": skipped,
        "edge_cases": [{"case": r["case"], "status": r["status"], "ok": r["ok"], "wall_s": r["wall_s"],
                        "detail": r["detail"]} for r in rows if r["kind"] == "edge"],
        "worst_case": [{"mode": r["mode"], "model": r["model"], "n": r["n"], "wall_s": r["wall_s"], "ok": r["ok"]}
                       for r in rows if r["kind"] == "worst"],
        "concurrent": {"requests": 3, "all_ok": all(r["ok"] for r in rows if r["kind"] == "concurrent"),
                       "total_s": round(t_concurrent, 2)},
        "requests": len(rows), "failures": [r for r in rows if not r["ok"]],
        "peak_memory_gb": round(mem.peak / 2**30, 2), "total_minutes": round((time.perf_counter() - T_START) / 60, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("machine", "startup_s", "models", "worst_case", "concurrent",
                                               "peak_memory_gb", "total_minutes")}, indent=1))
    print(f"{len(rows)} requests, {len(summary['failures'])} failures; wrote {out}")


if __name__ == "__main__":
    main()
