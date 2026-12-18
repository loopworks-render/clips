"""Render B-roll stills for the shot list on a CPU runner, with SD-Turbo.

Each queue item may carry "shots": one picture prompt per script beat. For each prompt this makes VARIANTS
pictures (different seeds), saved as webp under out/s/<id>/<beat>-<variant>.webp.
Env: SHARD (0 based), SHARDS, ONLY (comma ids), BUDGET_MIN, TEST (1 = time a few test prompts only).
Writes out/stills-part.json ({id: [[file, ...] per beat]}) and out/stills-report.txt.
"""
import hashlib, json, os, platform, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
SHARD = int(os.environ.get("SHARD", "0"))
SHARDS = int(os.environ.get("SHARDS", "1"))
BUDGET_MIN = float(os.environ.get("BUDGET_MIN", "320"))
ONLY = [s for s in os.environ.get("ONLY", "").split(",") if s]
TEST = os.environ.get("TEST") == "1"
VARIANTS = int(os.environ.get("VARIANTS", "2"))
W, H = int(os.environ.get("W", "512")), int(os.environ.get("H", "896"))
STEPS = int(os.environ.get("STEPS", "1"))
TW, TH = 480, 840
STYLE = ("cinematic still, shot on 35mm, photoreal, dramatic single key light from the left, deep shadows, "
         "rich contrast, shallow depth of field, no text, no words, no letters, no logos, no watermark")
NEG = "text, words, letters, caption, logo, watermark, signature, blurry, deformed hands, extra fingers, cartoon, illustration"
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def seed_for(key):
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)


def main():
    t_start = time.time()
    (OUT / "s").mkdir(parents=True, exist_ok=True)
    have = json.loads((ROOT / "stills.json").read_text()) if (ROOT / "stills.json").exists() else {}
    if TEST:
        tests = ["close-up of a laptop screen glowing in a dark room, a hand on the trackpad",
                 "stacks of gold coins on a dark wooden desk beside a calculator",
                 "a server room aisle with blinking blue lights, low angle",
                 "a person walking through a rainy city street at night, seen from behind",
                 "macro shot of a computer chip on a circuit board",
                 "a coffee cup and an open notebook on a desk at sunrise"]
        mine = [{"id": "test", "shots": tests}]
    else:
        queue = json.loads((ROOT / "queue.json").read_text())
        todo = [i for i in queue["items"] if i.get("shots") and i["id"] not in have and (not ONLY or i["id"] in ONLY)]
        mine = todo[SHARD::SHARDS]
    log(f"stills shard {SHARD + 1} of {SHARDS}: {len(mine)} reels; {os.cpu_count()} cores on {platform.machine()}; {W}x{H}, {STEPS} steps, {VARIANTS} per shot")
    part = {}
    if not mine:
        (OUT / "stills-part.json").write_text("{}\n")
        return 0
    import torch
    from diffusers import AutoPipelineForText2Image
    torch.set_num_threads(os.cpu_count() or 2)
    t0 = time.time()
    pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float32, safety_checker=None)
    pipe.set_progress_bar_config(disable=True)
    log(f"model loaded in {time.time() - t0:.0f}s")
    n_img, t_img = 0, 0.0
    for item in mine:
        if (time.time() - t_start) / 60 > BUDGET_MIN:
            log("time budget reached, stopping")
            break
        rid = item["id"]
        d = OUT / "s" / rid
        d.mkdir(parents=True, exist_ok=True)
        files = []
        for k, prompt in enumerate(item["shots"]):
            row = []
            for j in range(VARIANTS):
                t1 = time.time()
                g = torch.Generator("cpu").manual_seed(seed_for(f"{rid}:{k}:{j}"))
                img = pipe(prompt=f"{prompt}, {STYLE}", negative_prompt=NEG if STEPS > 1 else None,
                           num_inference_steps=STEPS, guidance_scale=0.0, width=W, height=H, generator=g).images[0]
                name = f"{k}-{j}.webp"
                img.save(d / name, "WEBP", quality=78, method=4)
                row.append(name)
                dt_ = time.time() - t1
                n_img += 1
                t_img += dt_
            files.append(row)
        # One strip image per reel (fewer files to serve): every still side by side, beat by beat.
        from PIL import Image
        tiles = [Image.open(d / f).convert("RGB").resize((TW, TH), Image.LANCZOS) for r in files for f in r]
        strip = Image.new("RGB", (TW * len(tiles), TH))
        for i, t in enumerate(tiles):
            strip.paste(t, (i * TW, 0))
        (OUT / "e").mkdir(exist_ok=True)
        strip.save(OUT / "e" / f"{rid}.webp", "WEBP", quality=64, method=5)
        part[rid] = {"b": [len(r) for r in files], "w": TW, "h": TH}
        log(f"{rid}: {len(tiles)} stills, strip {(OUT / 'e' / f'{rid}.webp').stat().st_size // 1024} KB")
    (OUT / "stills-part.json").write_text(json.dumps(part) + "\n")
    if n_img:
        log(f"made {n_img} stills, {t_img / n_img:.1f}s each on average")
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    finally:
        (OUT / "stills-report.txt").write_text("\n".join(lines) + "\n")
    sys.exit(rc)
