# Progress

Film: "One Day on Earth", 181.2 s (4349 frames), 1920x804, 24 fps.

Final versions of each shot (artifact names are `fr-<shot>-<start>-v<version>`):
dawn v2, everest v2, zhangjiajie v1, fuji v1, moraine v3, borabora v2, reef v1, canyon v3, dunes v1, uyuni v3, lofoten v2 (frames 182-285: v3), home v2.

**Finished.** The film is in the `film-v1` release: `One_Day_on_Earth.mp4` (93 MB) and `One_Day_on_Earth_MASTER.mp4` (685 MB).

To change something: edit the shot, push `render/queue.json` to render it, point `render/final.json` at the new run, and push that to assemble the film again.
The render jobs keep their full-size frames as workflow artifacts only for a limited time, so a later change may need the shots rendered again.

## 4K version (in progress, 2026-12-22)
- HD film (no grain) is finished and on the `film-v1` release.
- All shots are being re-rendered at 3840x1608 as version 4 (`"scale": 2.0`), previews go to the `proxies` release:
  - run 51044033514: canyon, zhangjiajie, fuji, dawn, home
  - run 51044067918: moraine, lofoten
  - run 51048066904: everest, dunes, reef
  - run 51049953928: uyuni, borabora
- When all are done: check the previews (`film/check.py`), then write `render/final.json` with `"scale": 2.0`, tag `film-v1`, every shot's source `[run id, 4]`, a new `rev`, and push it. `final.yml` then makes `One_Day_on_Earth_4K.mp4` (best quality), `One_Day_on_Earth_4K_small.mp4` (about 93 MB) and a new `One_Day_on_Earth.mp4` (HD, scaled down from 4K).
- Rendered pieces are kept for 7 days.
