# Deadlock Render Engine

[Back to the README](../README.md)

This is a separate part of the add-on and works differently from the rigs and maps. The rigs and maps rebuild
Deadlock's models and lighting inside Blender. The render engine doesn't rebuild anything: it starts **Deadlock
itself** and uses the game as the renderer. Blender drives the game's camera, and the game draws and lights your
rigs, game models and lights exactly as it would in a match.

## Starting it

Everything is under **Deadlock Rigs > Game** in the 3D View sidebar.

1. Press **Start Deadlock**, pick the map, the game resolution and the game files: **Default Game** leaves your
   installed mods out for the session, **With Mods** keeps them on so modded heroes, maps and effects show as in
   your game. The game starts through Steam (any Steam library) and Blender connects when it's up (1 to 2
   minutes). Sessions run on the game's D3D11 renderer.
2. Once connected, the render engine switches to **Deadlock (game)**: the viewport shows the game from your Blender
   view, and F12 renders come from the game.
3. **Quit Deadlock** when you're done. Your game settings are put back.

**Connect to Deadlock** joins a session that's already running, one started from Blender earlier (it has the
camera bridge). Disconnect puts back the camera and HUD settings the add-on changed.

The game runs as a local offline session with `-insecure`: no matchmaking and no VAC. The add-on refuses to connect
to a normal game launch.

## In the game

- **Rigs**: visible rigs are put into the game as their hero and follow your posing and keyframes. Use the X next to
  one to take it out, **Pose in Game** to bring it back.
- **Add Game Model**: opens a thumbnail browser of the game's models. The chosen model is placed at the 3D cursor as
  an empty; move, rotate and scale the empty and the game follows.
  - Search "bridge buff" for the four bridge buffs. The game draws its own effects for them: crystal, icon, beam and
    light. Added outside the Deadlock render engine they also get a crystal mesh for EEVEE and Cycles (the cracked
    ones in separate pieces to animate), which stays out of the game.
- **Add Game Effect**: opens a thumbnail browser of the game's particle effects. The chosen effect is placed at the 3D
  cursor as an empty; the game plays it from its Start Frame for its Length (set in the Game panel).
- **Meshes**: your own meshes (and curves, text...) show in the game, lit and shadowed by the map. Untick
  **Mesh in Game** on one to keep it out. Edits show once the mesh stops changing for a moment; simulations and
  other animated meshes play live. No collision yet.
  - Materials carry over from Blender.
  - Glass and water: the game has no refraction, so Transmission looks faint. For water like the game's, use
    Metallic 1, Roughness 0.1, a light blue-grey Base Color and Alpha 0.5, with Transmission at 0.
  - A mesh without a UV map gets the material's average colour.
  - **Hero Shading** lights the selected meshes like a hero (toon light, rim light, outline) instead of like a prop.
- **Rig Meshes in Game** (on by default): the game draws a rig's own meshes with the hero's game materials, so the
  face rig (shape keys, face bones, mouth) shows live. Off: the game's hero model, posed by the body bones only.
- **Add Game Light**: a spot light the game draws, shadows included (also in match maps). Any spot, point or area
  light with **Light in Game** on works the same way (disk and ellipse area lights become rectangles of the same
  area). **Light Fog** makes it shine in the game's volumetric fog, for
  visible beams (only where there is fog). A moved light is put back in the game once it stops, so its shadows
  fit where it is.
- **Map**: choose what of the map is in the game (Patrons, Walkers, Guardians, Mid-boss, troopers, neutral camps and
  more), then **Reload Map** to apply it. Reloading brings everything back as at the start of a match (10 to 15
  seconds).
- **Pause Game**: stops the game clock so effects, animation and NPCs hold still. F12 and animation renders still
  step it by the frame time.
- **Two viewports**: two 3D views in Rendered shading are both live, for example the camera view and a free view
  while you animate. The game draws both in the same frames, so it runs at about half its usual frame rate. The
  view looking through the camera is the main one: Clip Start and the render layer come from it, and the game's
  depth of field (set from the main view) applies to both. A third Rendered view only shows a message.
- **Map collision**: connecting adds the loaded map's collision as a hidden mesh that lines up with the game
  (Deadlock Collision collection). Shift+Right-click and snapping land on the game's floors and walls, and
  simulations (cloth, rigid bodies, fluids, particles) collide with them. It never goes to the game or into
  renders. The first one of a map takes a few seconds (Midtown about 10). Delete it in the Outliner if you don't
  want it: it stays gone until the game loads another map. Prop collision is a few cm off the prop, and some small
  props have none.

## Rendering

F12 and animation renders come from the game. The camera's roll, Clip Start/End and the
render region are followed. If the camera is wider than the game can draw (120 degrees vertical), the Game panel
warns, since the edges would be stretched.

- **Render Resolution** (Render tab > Deadlock Game): renders bigger than the game window are drawn by the game at the
  output size, also past what your screen can show (8K and more; the window itself stays as it is). **Twice
  Output** draws at double the output size and averages it down for smoother edges. **Game Window** scales the
  window's frames instead. Bigger sizes take more video memory (8K about 3.5 GB more than 1080p): if it doesn't
  fit, the game draws as big as fits and the render says so.
- **Colour** (Render tab > Deadlock Game): **Game Picture** is the frame the game shows. **Scene Linear** is the
  game's HDR scene before its exposure, bloom, vignette and tonemap, for EXR output and grading. It is on the same
  scale as the add-on's Blender map renders: the Game Look compositor of a linked map turns it back into the
  game's picture. The render layers come out in Scene Linear too. Needs a D3D11 session (the default).
- **Depth of field**: the camera's Depth of Field settings (focus, F-stop, blades, rotation, ratio) blur the game's
  frame by its own depth, with a preview in the viewport.
- **Motion Blur** (Render tab): position, shutter and shutter curve as in Eevee. Eevee's Steps field sets how many
  game captures make up each frame (F12 only).
- **Passes** (View Layer tab): Z and Mist from the game's depth, Normal (world space, with normal maps) from the
  game's normals debug view, Emission (what glows: effects, flames, fire, lit windows, signs, glowing glass and other
  self-illuminated surfaces, in Scene Linear units), and Cryptomatte Object, Material and
  Asset. Normal takes one more game frame per render frame, Emission two (three with Game Picture). Blender
  objects get their own IDs where they line up with the game's depth; the rest of the frame is one
  "Deadlock world" ID.
- **Layers** (View Layer tab): render only World, Characters or Effects, with soft edges and alpha, so they can be
  composited separately. **Shadows** is what the characters' shadows darken on the map (white elsewhere): Multiply
  it over World to get the map as the Combined shows it. **Viewport** picks which layer the viewport shows.
- Props, rigs, lights and effects disabled in renders are left out of F12 renders; objects hidden only in the
  viewport still render.
- Clip effects fire in the game at the clip's age, also in paused replays.

## Replays

**Game > Replay** plays Deadlock replays (`.dem`, e.g. from the game's `citadel/replays` folder) in the game, so
they can be rendered like anything else.

- The Blender timeline scrubs, pauses and plays the replay. **Mark Events** puts the kills on it as markers (who
  died, who killed them). The player list jumps the view to a hero or hides one.
- Rigs, lights and Mesh in Game props show up in replays as client-side models; rig bodygroups and clip effects
  carry over.
- **Match**: paste a match ID (or a link with one) and download its replay. Uses the connected game for the replay
  salts.
- **Watch Live** follows a live match through a local relay, with a timeline that seeks within what has been cached
  so far. When the match ends you're offered the full replay, or **Play Recorded Match** plays the cached part
  right away.

## Replay bake

**Game > Replay > Bake** puts the heroes and NPCs of a replay onto rigs, with what they did keyed on the timeline.
It reads the `.dem` itself: the game isn't needed, except for ragdolls.

1. Pick a replay and press **Read Replay**. The timeline becomes the match (frame 0 is its start).
2. Set the timeline's preview range around the part you want. Baking takes about a minute per 30 s of replay.
3. Tick the heroes. Their rigs need to be built first (under Rigs); heroes without one are left out.
4. **NPCs**: None, Near Heroes (within the Distance) or All, for the ticked kinds: Troopers, Guardians, Walkers,
   Base Guardians, Patrons, Mid-boss and Neutral Camps.
5. Press **Bake**.

- **Effects** bakes the particle effects the replay records (gunfire, abilities, deaths) and bullet tracers. The
  render engine plays them.
- Deaths: with the game playing the same replay, Bake first plays each death there (about 15 s each) to record the
  ragdoll. Without it, heroes vanish when they die.
- In the render engine, **Leave Replay** switches the game to the map without its own NPCs, bosses and pickups, so
  only the baked ones show.
- Some neutral camp creatures only hold their pose.

## Memory

The game itself uses about 7 to 9 GB on Midtown, on top of Blender. Don't build maps while it's running, and don't
expect a full Midtown `.blend` and Midtown in the game to fit together in 32 GB.

## After a game update

The render engine hooks into the running game, so a Deadlock update can break it until the add-on is updated.
Rigs and maps aren't affected.

If something goes wrong, the Game panel shows the error and the path of its log. Send that log in the
[DeadlockForge Discord](https://discord.gg/DkwQ2baWfb).
