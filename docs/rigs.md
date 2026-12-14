# Rigs

[Back to the README](../README.md)

## What you get

- Every hero, their transformed forms (Silver's werewolf, Calico's cat, Baba's pigeon, Ivy's stone form) and the NPCs
  (patrons, Guardians, Walkers, Mid-boss, troopers, the neutral camps, the Rat King's rats)
- IK/FK arms and legs, foot roll, torso and head controls, tails, hand poses
- Face rigs with expressions and lip sync shapes for most heroes
- Hair and cloth physics
- Weapons and props, plus the hero's extra models (Bebop's hook, Grey Talon's owl, Paige's dragon...)
- The game's animations: load any clip onto the rig, or insert it into your own animation
- Ability and clip particle effects added straight from the animations you load
- Retarget animations from other skeletons onto a hero

| | |
|---|---|
| ![Violet's face controls](img/violet_face_controls.png) | ![Vyper's tail](img/vyper_tail.png) |
| ![Dynamo's Singularity with its effects](img/dynamo_effects.png) | ![Violet's rig](img/violet_rig.png) |

## Building a rig

Open the sidebar in the 3D View (N) > Deadlock Rigs, pick a hero and press Build Rig.

![The Deadlock Rigs panel](img/addon_panel.png)

The first build downloads Source2Viewer-CLI (about 60 MB) to read the game files. Rigs are saved to
`Documents/DeadlockRigs/<hero>/`.

If you have mods installed that change the hero, **Include Mods** builds the rig from them (skins, textures). A mod
that swaps the whole model gets the body rig only: the face rig is made for the game's mesh and doesn't fit another.

After an add-on update, a rig that the update changes (new face, fixes, new toggles) shows "Built by an older add-on,
rebuild" under the hero list. Rebuild Rig keeps the previous one as `<hero>_rig.old.blend`.

## Using a rig

- The rig's controls are in the sidebar under **Hero Rig**, in Pose Mode.
- **Export Animations** once per hero to get its game clips, then use **Game Animations** to load them.
- **Clip Effects** adds the particle effects for the loaded clips: Add Clip Effects for what the animation itself
  plays, Add Ability Effects for the ability's buffs, domes and auras.
- **Export to Game** (under Game Animations) turns your edit of a game clip into a mod: load a clip as a new action,
  change it, Export to Game, and pick where to save the .vpk and its name. It replaces the hero's clip of that name,
  or the one picked under Replace clip. Installing it is up to you: put it in Deadlock's `citadel/addons` folder as
  `pakNN_dir.vpk` (with `Game citadel/addons` in gameinfo.gi), or add it with a mod manager. Arms and legs follow your
  edit (the game's IK targets move with the hands and feet); the hero's travel stays the game's. Additive clips (aim
  and flinch layers) and clips the hero shares from another skeleton can't be replaced.
- **Retarget Animation** (under Hero Rig) puts an animation from another skeleton onto the hero. Bones the name rules
  miss go in the **Bone Map**. Insert at frame adds the clip into the current action; legs FK, IK and plant keep
  the feet out of the floor.
- Opening a rig file without the add-on: allow "Run Python Scripts" so the panel loads.

## Faces

Full face rigs (brows, lids, eyes, cheeks, nose, mouth, jaw and tongue, with expressions and lip sync):

Abrams, Apollo, Baba, Billy, Calico, Celeste, Drifter, Graves, Grey Talon, Haze, Holliday, Infernus, Ivy, Kelvin,
Lady Geist, Lash, McGinnis, Mina, Mirage, Mo (riding Krill), Nurse Harrow, Paige, Pocket, Rat King, Rem, Shiv,
Silver, Solomon, The Doorman, Venator, Victor, Vindicta, Violet, Viscous, Vyper, Warden, Wraith and Yamato.

A few have less:

- Bebop and Paradox: parts instead of a face (Bebop's jaw and monocle, Paradox's hourglass)
- Deadman Danny: jaw only
- Krill: snout only
- The transformed forms (Silver's werewolf, Calico's cat, Baba's pigeon, Ivy's stone form): no face yet
- Dynamo, Seven and Sinclair: no face

Props on the face (cigars, toothpicks, straps) move with the skin under them.

![Violet's expressions](img/faces_violet.png)
![Abrams' expressions](img/faces_abrams.png)

### Your own poses

**Save as Pose Asset** (under Expressions and Hands) saves the face (every slider and face control) and the
selected bones, such as the fingers, as a pose asset in the current file or one of your asset libraries. Apply it
from Blender's Pose Library (the asset shelf in Pose Mode) on any rig of the same hero. The thumbnail is drawn from the front of the rig, framed on the face and the selected bones, as the 3D View shows it (overlays off). Like any pose asset, it only
changes the selected bones when some are selected, so deselect all to get the whole saved pose.

### Lip sync

Hero Rig > Expressions > **Lip Sync** makes the active rig's face talk:

- **Voice Line**: the hero's own lines from your game (All Heroes for everyone else's, the announcers and
  shopkeepers). Search, narrow it to one type (Kills, Abilities, Conversations, Pings and the rest, as on
  deadlockforge.net), pick a line, play it with the play button. Sound mods you have installed are used as the game
  plays them.
  Conversation lines are listed one by one ("To Abrams: ..."); picking one shows the whole conversation, so you can
  find the replies and add them on the other heroes' rigs with Insert at Current Frame.
- **Audio File**: your own recording. Typing what is said in Text gives better mouth shapes.
- **Text Only**: mouth shapes from typed text alone, no audio, at the Speed you set.

**Add Lip Sync** replaces the rig's lip sync (and its sound) from the first frame; **Insert at Current Frame** adds
the line at the playhead, cutting a line it overlaps where the new one starts. The audio goes in the Video Sequencer
(packed into the .blend; the add-on sets the Sequencer Scene in the editor's header to your scene if it was empty) and the mouth is keyed on the rig's "Lip Sync" NLA track, over the body animation.

**Mouth Shapes** works out lips, jaw and tongue from the words with
[Rhubarb Lip Sync](https://github.com/DanielSWolf/rhubarb-lip-sync) (downloaded once, about 90 MB, needs Allow Online
Access), opening wider on louder syllables; **Jaw Only** opens the jaw with the loudness, for efforts and screams.
**Blinks and Brows** adds blinks every few seconds and small brow lifts on stressed words. Strength scales the
whole mouth. Playback is switched to Sync to Audio so the sound stays in step with the mouth.

## Hands

![Hand poses](img/hands.png)
