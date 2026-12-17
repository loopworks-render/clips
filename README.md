# clips

Short looping motion clips made from text prompts with open weights on free GitHub Actions runners.

- `queue.json` lists the clips to make: an id and a prompt for each.
- `.github/workflows/render.yml` splits the clips that are not made yet across 20 parallel jobs on weeknights, then commits them to `clips/` and records each one in `manifest.json`.
- `reports/` keeps one short report per run: clips made, minutes per clip, and how long each job waited for a runner.

Model: AnimateDiff-Lightning (4 step) on the epiCRealism Stable Diffusion 1.5 checkpoint, both pulled from Hugging Face. Each clip is 16 frames at 320x576, upscaled to 480x864, smoothed to 24 fps and played forward then back so it loops.

No secrets, accounts or paid services are used.
