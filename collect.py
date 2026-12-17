"""Merge the shards' output into clips/ and manifest.json, and write a run report.

Reads parts/out-<n>/ (each with part.json, report.txt and mp4 files) and, if JOBS_JSON is set, the run's job list
from the GitHub API to report how long each job waited for a runner.
"""
import datetime as dt, hashlib, json, os, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARTS = ROOT / "parts"
manifest = json.loads((ROOT / "manifest.json").read_text())
added, minutes, lines = 0, [], []
for d in sorted(PARTS.glob("out-*"), key=lambda p: int(p.name.split("-")[1])) if PARTS.exists() else []:
    part = json.loads((d / "part.json").read_text()) if (d / "part.json").exists() else {}
    for cid, entry in part.items():
        src = d / f"{cid}.mp4"
        if not src.exists() or src.stat().st_size != entry["bytes"] or hashlib.sha1(src.read_bytes()).hexdigest() != entry["sha1"]:
            lines.append(f"skipped {cid}: file missing or does not match")
            continue
        shutil.copyfile(src, ROOT / "clips" / f"{cid}.mp4")
        manifest[cid] = entry
        added += 1
        minutes.append(entry["minutes"])
    if (d / "report.txt").exists():
        summary = [l for l in (d / "report.txt").read_text().splitlines() if l.startswith(("SUMMARY", "shard", "FAILED", "stopping"))]
        lines += summary
(ROOT / "manifest.json").write_text(json.dumps(dict(sorted(manifest.items())), indent=1) + "\n")

waits = []
if os.environ.get("JOBS_JSON") and Path(os.environ["JOBS_JSON"]).exists():
    jobs = json.loads(Path(os.environ["JOBS_JSON"]).read_text()).get("jobs", [])
    for j in jobs:
        if not j["name"].startswith("render") or not j.get("started_at") or not j.get("created_at"):
            continue
        wait = (dt.datetime.fromisoformat(j["started_at"].replace("Z", "+00:00")) - dt.datetime.fromisoformat(j["created_at"].replace("Z", "+00:00"))).total_seconds() / 60
        waits.append(wait)
        lines.append(f"{j['name']}: waited {wait:.1f} min for a runner, ended {j.get('conclusion')}")

queue = json.loads((ROOT / "queue.json").read_text())
left = sum(1 for i in queue["items"] if i["id"] not in manifest)
avg = sum(minutes) / len(minutes) if minutes else 0
head = [f"render run {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}",
        f"TOTAL clips_added={added} avg_min_per_clip={avg:.1f} max_wait_min={max(waits) if waits else 0:.1f} still_to_make={left} made_in_all={len(manifest)}"]
report = "\n".join(head + lines) + "\n"
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / f"{dt.date.today().isoformat()}-{os.environ.get('GITHUB_RUN_ID', 'local')}.txt").write_text(report)
print(report)
