# Progress: ONE DAY ON EARTH

A ~3 min film that follows one day of light around the planet. 1920x804, 24 fps.
Cycles renders surfaces; `film/vol.py` adds clouds/mist/shafts against the depth buffer; `film/orbit.py` renders the space shots.

Order: dawn (orbit) > everest > zhangjiajie > fuji > moraine > borabora > reef (underwater) > canyon > dunes > uyuni > lofoten (aurora) > home (orbit)

Workflow: tune a shot with `film/t.sh`, approve full-size crops, add it to `render/queue.json`, push. Each push renders those shots on 20 machines.
Artifacts are `fr-<shot>-<first frame>-v<version>` (linear EXR). Then `film/edit.py` assembles, grades, scores and encodes.

| shot | state |
|---|---|
| everest | rendering v1 |
| dawn, home | rendering v1 |
| borabora, canyon, moraine | rendering v1 |
| lofoten, dunes, uyuni | rendering v1 |
| zhangjiajie, fuji, reef | building |
