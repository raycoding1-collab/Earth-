# One Day on Earth

**[Watch or download the film](https://github.com/raycoding1-collab/Earth-/releases/tag/film-v1)** (3:01, 1920x804, 24 fps, with sound)

A three-minute animated film: one day of light, carried around the planet through ten of its most beautiful places.

Orbit at dawn → Mount Everest → Zhangjiajie → Mount Fuji → Moraine Lake → Bora Bora → the coral reef → Grand Canyon → the Sahara → Salar de Uyuni → Lofoten → home.

Everything on screen is computer-generated. 1920×804, 24 frames a second.

## How it is made

| Part | File |
|---|---|
| The places, one file each | `film/shotdefs/` |
| Terrain, trees, sky, clouds, stars, water | `film/terr.py`, `trees.py`, `skyio.py`, `vol.py`, `night.py`, `aqua.py` |
| Earth from space | `film/orbit.py` |
| Edit, transitions, colour, titles | `film/edit.py` |
| Music and sound | `film/score.py` → `audio/score.flac` |
| Rendering on 20 machines at once | `.github/workflows/render.yml`, started by `render/queue.json` |
| Final assembly | `.github/workflows/final.yml`, started by `render/final.json` |

Landscapes are rendered with Blender Cycles. Skies, clouds and the space shots use custom code in this repository.

## Credits and sources

- Elevation: Copernicus DEM (© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA), USGS 3DEP, ArcticDEM (Polar Geospatial Center)
- Ground colour: contains modified Copernicus Sentinel-2 data
- Earth from space: Natural Earth; night-light and cloud maps from the three-globe package (MIT)
- Instruments: FluidR3 and MuseScore soundfonts
- Typefaces: Cinzel, Cormorant Garamond and Jost (SIL Open Font License)

Zhangjiajie, the coral reef and the Sahara dunes are imagined rather than surveyed. The other landscapes start from real elevation data, with added rock and forest detail. The sun is sometimes placed for beauty rather than accuracy.
