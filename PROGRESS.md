# Progress

Film: "One Day on Earth", 181.2 s (4349 frames), 1920x804, 24 fps.

Final versions of each shot (artifact names are `fr-<shot>-<start>-v<version>`):
dawn v2, everest v2, zhangjiajie v1, fuji v1, moraine v3, borabora v2, reef v1, canyon v3, dunes v1, uyuni v3, lofoten v2 (frames 182-285: v3), home v2.

**Finished.** The film is in the `film-v1` release: `One_Day_on_Earth.mp4` (93 MB) and `One_Day_on_Earth_MASTER.mp4` (685 MB).

To change something: edit the shot, push `render/queue.json` to render it, point `render/final.json` at the new run, and push that to assemble the film again.
The render jobs keep their full-size frames as workflow artifacts only for a limited time, so a later change may need the shots rendered again.

## 2.5K version (PAUSED on request, 2026-12-22)
- HD film (no grain) is finished and on the `film-v1` release.
- The 4K render was cancelled on request. The film will be rendered at 2560x1072 instead.
- **Do not start it until the owner says so:** another render has to finish first.
- To start: copy `render/queue-2.5k.json` over `render/queue.json` and push (one run, 253 pieces, version 5).
- When it is done: check the previews on the `proxies` release (`film/check.py`), then write `render/final.json` with `"scale": 1.3333333`, tag `film-v1`, every shot's source `[run id, 5]` and a new `rev`, and push it. `final.yml` then makes `One_Day_on_Earth_2.5K.mp4` (best quality), `One_Day_on_Earth_2.5K_small.mp4` (about 93 MB) and a new `One_Day_on_Earth.mp4` (HD, scaled down from 2.5K).
- Rendered pieces are kept for 7 days.
