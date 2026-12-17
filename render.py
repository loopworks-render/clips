"""Render one shard of the clip queue on a CPU runner.

Env: SHARD (0 based), SHARDS, BUDGET_MIN (minutes for this job, model load included), MAX_CLIPS (0 = no cap), ONLY (comma ids).
Writes out/<id>.mp4, out/part.json ({id: entry}) and out/report.txt.
"""
import datetime as dt, hashlib, json, os, platform, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
SHARD = int(os.environ.get("SHARD", "0"))
SHARDS = int(os.environ.get("SHARDS", "1"))
BUDGET_MIN = float(os.environ.get("BUDGET_MIN", "320"))
MAX_CLIPS = int(os.environ.get("MAX_CLIPS", "0") or "0")
ONLY = [s for s in os.environ.get("ONLY", "").split(",") if s]
MODEL = "ByteDance/AnimateDiff-Lightning 4 step + emilianJR/epiCRealism"
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def todo_items():
    queue = json.loads((ROOT / "queue.json").read_text())
    manifest = json.loads((ROOT / "manifest.json").read_text())
    todo = [i for i in queue["items"] if i["id"] not in manifest and (not ONLY or i["id"] in ONLY)]
    return queue, todo


def main():
    t_start = time.time()
    OUT.mkdir(exist_ok=True)
    queue, todo = todo_items()
    mine = todo[SHARD::SHARDS]
    log(f"shard {SHARD + 1} of {SHARDS}: {len(mine)} of {len(todo)} clips; {os.cpu_count()} cores on {platform.machine()}")
    try:
        mem = [l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0].split()[1]
        log(f"memory {int(mem) // 1024} MB")
    except Exception:
        pass
    part = {}
    if not mine:
        (OUT / "part.json").write_text("{}\n")
        return 0

    import torch
    from diffusers import AnimateDiffPipeline, EulerDiscreteScheduler, MotionAdapter
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    torch.set_num_threads(os.cpu_count() or 2)
    t0 = time.time()
    steps = 4
    adapter = MotionAdapter()
    adapter.load_state_dict(load_file(hf_hub_download("ByteDance/AnimateDiff-Lightning", f"animatediff_lightning_{steps}step_diffusers.safetensors"), device="cpu"))
    pipe = AnimateDiffPipeline.from_pretrained("emilianJR/epiCRealism", motion_adapter=adapter, torch_dtype=torch.float32, safety_checker=None)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing", beta_schedule="linear")
    pipe.enable_vae_slicing()
    load_min = (time.time() - t0) / 60
    log(f"model loaded in {load_min:.1f} min")

    per_clip = []
    for item in mine:
        if MAX_CLIPS and len(per_clip) >= MAX_CLIPS:
            break
        used = (time.time() - t_start) / 60
        if per_clip and used + max(per_clip) * 1.1 > BUDGET_MIN:
            log(f"stopping: {used:.1f} min used, next clip would pass the {BUDGET_MIN:.0f} min budget")
            break
        t1 = time.time()
        seed = int(hashlib.sha1(item["id"].encode()).hexdigest()[:8], 16)
        frames = pipe(prompt=f"{item['prompt']}, {queue['style']}", negative_prompt=queue.get("negative", ""), guidance_scale=1.0,
                      num_inference_steps=steps, num_frames=16, width=320, height=576,
                      generator=torch.Generator("cpu").manual_seed(seed)).frames[0]
        tmp = ROOT / "frames" / item["id"]
        tmp.mkdir(parents=True, exist_ok=True)
        for n, f in enumerate(frames):
            f.save(tmp / f"{n:03d}.png")
        dest = OUT / f"{item['id']}.mp4"
        vf = ("scale=480:864:flags=lanczos,minterpolate=fps=24:mi_mode=mci:mc_mode=aobmc:vsbmc=1,"
              "split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1,format=yuv420p")
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "8", "-i", str(tmp / "%03d.png"), "-filter_complex", vf,
                            "-c:v", "libx264", "-profile:v", "main", "-preset", "slow", "-crf", "26", "-movflags", "+faststart", "-an", str(dest)],
                           capture_output=True, text=True)
        if r.returncode != 0 or not dest.exists():
            log(f"FAILED {item['id']}: {r.stderr[-300:]}")
            continue
        mins = (time.time() - t1) / 60
        per_clip.append(mins)
        part[item["id"]] = {"model": MODEL, "prompt": item["prompt"], "made": dt.date.today().isoformat(),
                            "bytes": dest.stat().st_size, "minutes": round(mins, 1), "sha1": hashlib.sha1(dest.read_bytes()).hexdigest()}
        (OUT / "part.json").write_text(json.dumps(part, indent=1) + "\n")
        log(f"made {item['id']} in {mins:.1f} min, {dest.stat().st_size // 1024} KB")
    avg = sum(per_clip) / len(per_clip) if per_clip else 0
    log(f"SUMMARY shard={SHARD + 1} clips={len(per_clip)} avg_min_per_clip={avg:.1f} load_min={load_min:.1f} run_min={(time.time() - t_start) / 60:.1f}")
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    finally:
        OUT.mkdir(exist_ok=True)
        if not (OUT / "part.json").exists():
            (OUT / "part.json").write_text("{}\n")
        (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    sys.exit(code)
