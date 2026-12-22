# Progress

Film: "One Day on Earth", 181.2 s (4349 frames), 1920x804, 24 fps.

Final versions of each shot (artifact names are `fr-<shot>-<start>-v<version>`):
dawn v2, everest v2, zhangjiajie v1, fuji v1, moraine v3, borabora v2, reef v1, canyon v3, dunes v1, uyuni v3, lofoten v2 (frames 182-285: v3), home v2.

**Finished.** The film is in the `film-v1` release: `One_Day_on_Earth.mp4` (93 MB) and `One_Day_on_Earth_MASTER.mp4` (685 MB).

To change something: edit the shot, push `render/queue.json` to render it, point `render/final.json` at the new run, and push that to assemble the film again.
The render jobs keep their full-size frames as workflow artifacts only for a limited time, so a later change may need the shots rendered again.
