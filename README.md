# Deadlock Rigs

A Blender add-on that builds animation rigs of Deadlock heroes, NPCs and maps from your own game install, and can
use Deadlock itself as a render engine.

[![Install Deadlock Rigs](https://img.shields.io/badge/Install-Deadlock%20Rigs-E95420?logo=blender&logoColor=white&style=for-the-badge)](https://sirsyorrz.github.io/deadlockrigs/)

![Violet's rig in Blender](docs/img/violet_rig.png)

## Install

Needs Blender 5.1 or newer and Deadlock installed through Steam. Works on Windows and Linux.

Open the **[install page](https://sirsyorrz.github.io/deadlockrigs/)** and drag the button for your platform into
Blender. Blender keeps the add-on up to date from then on.

Then open the sidebar in the 3D View (N) > Deadlock Rigs, pick a hero and press Build Rig.

## Rigs

Every hero, their transformed forms and the NPCs, with IK/FK limbs, hair and cloth physics, weapons and props. Load
the game's animations onto them, with the particle effects the animations play, or retarget animations from other
skeletons.

Most heroes also get a face rig: on-face controls for the brows, eyelids, eyes, mouth and jaw, built on
ARKit-style shape keys, with one-click expressions (smile, angry, surprised...). A few heroes have a partial face or
none; the [Rigs guide](docs/rigs.md#faces) lists them.

- Lip sync from the heroes' own voice lines (filtered by type, conversations included), your own audio or plain
  text, keyed on its own NLA track with the sound in the Video Sequencer
- Heroes with a model swap mod can be built from the mod (body rig only, the game's face doesn't fit another mesh)

**[Rigs guide](docs/rigs.md)**

| | |
|---|---|
| ![Violet's face controls](docs/img/violet_face_controls.png) | ![Dynamo's Singularity with its effects](docs/img/dynamo_effects.png) |

## Maps

Midtown and the Hideout, built from your install and lit like the game, with NPCs, ziplines and particles.
Midtown is big: it takes a while to build and uses a lot of memory, so crop it down before working in it.

**[Maps guide](docs/maps.md)** (includes memory use and cropping)

![Midtown in Blender](docs/img/midtown_street.jpg)

## Deadlock Render Engine

A separate part of the add-on. Instead of rebuilding things in Blender, it starts Deadlock itself and uses the game
as the renderer: Blender drives the game's camera, and your rigs, game models and lights are drawn and lit by the
game. Runs as a local offline session (no matchmaking, no VAC).

- F12 and animation renders from the game, with depth of field and motion blur
- Renders bigger than your screen: the game draws at the output size (8K, 16K), with optional 2x supersampling
- EXR-ready output: Scene Linear colour (the game's HDR before tonemap), Z, Mist, Normal, Emission and Cryptomatte
  passes, and separate World, Characters (also one per rig) and Effects layers with alpha
- Your own Blender meshes and materials drawn and lit in the game (Mesh in Game), plus game models and lights
- Replays: play a `.dem`, download one by match ID or watch a live match, scrubbed from the Blender timeline, with
  your rigs and props in it
- Start the game with or without your installed mods

**[Render engine guide](docs/render-engine.md)**

### 16K screenshots

Midtown rendered by the game at 16384 x 9216, scaled to 12288 x 6912. Click one for the full PNG (55 to 70 MB
each).

| | |
|---|---|
| [![Chinatown](docs/img/render_chinatown.jpg)](https://github.com/Sirsyorrz/deadlockrigs/raw/master/docs/screenshots/chinatown_12k.png) | [![Blue lane](docs/img/render_bluelane.jpg)](https://github.com/Sirsyorrz/deadlockrigs/raw/master/docs/screenshots/bluelane_12k.png) |
| [![Yellow lane](docs/img/render_yellowlane.jpg)](https://github.com/Sirsyorrz/deadlockrigs/raw/master/docs/screenshots/yellowlane_12k.png) | [![Green lane](docs/img/render_greenlane.jpg)](https://github.com/Sirsyorrz/deadlockrigs/raw/master/docs/screenshots/greenlane_12k.png) |

## Replay Bake

Turns a stretch of a Deadlock replay (`.dem`) into animation: the heroes and NPCs go onto their rigs with what they
did in the match, keyed on the timeline. It reads the replay file itself, so the game isn't needed. Use the result
on an imported map or as puppets in the Deadlock Render Engine.

- Pick the heroes, and the troopers, bosses and neutral camps near them (or all of them)
- The match's particle effects (gunfire, abilities, deaths) and bullet tracers, played by the render engine
- With the game playing the same replay, deaths are recorded from the game as ragdolls

**[Replay bake guide](docs/render-engine.md#replay-bake)**

## Help

Questions and bug reports: the [DeadlockForge Discord](https://discord.gg/DkwQ2baWfb). For build problems, turn on
"Keep build files" in the add-on preferences and send the build log (Show Build Log).

## Credits

- Miruneko, [Deadlock Map Optimizer](https://github.com/Miruneko0/Deadlock-Map-Optimizer): the idea behind Crop.
- spenzo: his Blender port of Midtown and merging its objects.
- Divined, Deadlock Bridge: particle simulation and shading (`tools/deadlock_bridge`, GPL-3.0-or-later).
- [Rhubarb Lip Sync](https://github.com/DanielSWolf/rhubarb-lip-sync) (MIT): mouth shapes for Lip Sync, downloaded
  on first use.
- [Source 2 Viewer / ValveResourceFormat](https://github.com/ValveResourceFormat/ValveResourceFormat): map export and
  the shaders the map lighting is ported from.

## License

GPL-3.0-or-later. Source2Viewer-CLI is from
[Source 2 Viewer](https://github.com/ValveResourceFormat/ValveResourceFormat) (MIT).
