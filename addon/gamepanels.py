"""The Deadlock render engine's panels, buttons and settings: the sidebar's Game panel, Render and View Layer
properties, starting and connecting to the game. The link to the game itself is gamerender's (gamerender._link)."""
import math
import os
import subprocess
import threading
import time

import bpy

from . import bridgebuffs, gamelaunch, gamerender, gamevolume, mapversions, modelgeo, uitext
from .gamelayers import LAYER_CLASSES, RENDER_LAYERS, SHADOW_LAYER
from .gamelights import LIGHT_FOG_KEY, LIGHT_KEY, wants_game_light
from .gamerender import (EFFECT_ADDED_KEY, ENGINE_ID, MESH_KEY, MESH_TYPES, NPR_KEY, PLATE_GROUP, PORT, PROP_KEY,
                         RIG_MESH_KEY, URN, VOLUME_KEY, WORLD_DEFAULT_OFF, WORLD_GROUPS, classes_off, connect, game_dir,
                         game_model_path, motion_blur_steps, plate_compositor, prop_model, puppet_armature,
                         reconnect_after_load, rig_mesh_owner, search_game_models, show_game_in_viewports,
                         start_session, wants_game_mesh, world_off, write_plate)


class DLR_OT_game_plate(bpy.types.Operator):
    bl_idname = 'dlr.game_plate'
    bl_label = 'Game Plate for Camera'
    bl_description = ('Grab the game\'s view of the scene camera with its depth and composite renders over it '
                      '(the game\'s walls and props hide what is behind them). Turns on Transparent film and the Z '
                      'pass; the plate matches the game best with the Standard view transform')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        lk = gamerender._link
        return lk is not None and lk.running and context.scene.camera is not None

    def execute(self, context):
        notes = []
        try:
            w, h = write_plate(context.scene, context.evaluated_depsgraph_get(), warn=notes.append)
        except (OSError, ValueError, TimeoutError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        plate_compositor(context.scene)
        done = f'game plate {w}x{h} with depth; compositor set to "{PLATE_GROUP}"'
        self.report({'WARNING'} if notes else {'INFO'}, '; '.join([done] + notes))
        return {'FINISHED'}


class DLR_OT_game_connect(bpy.types.Operator):
    bl_idname = 'dlr.game_connect'
    bl_label = 'Connect to Deadlock'
    bl_description = 'Connect to a running -insecure Deadlock session (netcon port) and drive its camera'

    port: bpy.props.IntProperty(default=PORT)

    def execute(self, context):
        try:
            connect(context, self.port)
        except ConnectionRefusedError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        except OSError as error:
            self.report({'ERROR'}, f'no game console on port {self.port}: {error}')
            return {'CANCELLED'}
        return {'FINISHED'}


def _maps_root():
    from . import output_dir
    return output_dir()


_version_items_kept = []  # Blender reads dynamic enum strings after the callback returns: keep them alive


def _map_version_items(self, context):
    items = [('CURRENT', 'Current', 'The map as the game has it now', 0)]
    for i, entry in enumerate(mapversions.versions(self.map)):
        build = f' ({entry["build"]})' if entry.get('build') else ''
        where = ('downloaded' if mapversions.downloaded(_maps_root(), entry)
                 else f'downloaded when started, {entry["size"] / 1e6:.0f} MB')
        items.append((entry['id'], entry['label'] + build, f'{entry.get("description") or "An older build"} ({where})',
                      i + 2))
    items.append(('CUSTOM', 'Custom .vpk', 'A map .vpk of your own, picked after Start: another build of this map, '
                                           'or a different map', 1))
    _version_items_kept[:] = items
    return items


START_DIALOG_WIDTH = 340


class DLR_OT_game_start(bpy.types.Operator):
    bl_idname = 'dlr.game_start'
    bl_label = 'Start Deadlock'
    bl_description = ('Launch Deadlock through Steam as a local -insecure session (no matchmaking, no VAC) with the '
                      'camera bridge, and connect when it is up (1-2 minutes). Your game settings are put back '
                      'when it quits')

    map: bpy.props.EnumProperty(name='Map', items=(
        ('dl_hideout', 'Hideout', 'The hideout the game starts in (loads fastest)'),
        ('dl_midtown', 'Midtown', 'The match map (needs more memory)'),
    ), update=lambda self, context: setattr(self, 'version', 'CURRENT'))
    version: bpy.props.EnumProperty(
        name='Version', items=_map_version_items,
        description='Which build of the map the session loads. Your game files stay as they are: another build is '
                    'mounted for this session only')
    resolution: bpy.props.EnumProperty(name='Game Resolution', default='2160', items=(
        ('2160', '3840 x 2160', 'Sharpest viewport; renders up to 4K come from 4K frames (averaged down). Capped at '
                                'the screen size: bigger renders are drawn at their own size (Render Properties > '
                                'Deadlock Game > Render Resolution)'),
        ('1440', '2560 x 1440', ''),
        ('1080', '1920 x 1080', 'Lightest on the viewport'),
    ))
    mods: bpy.props.EnumProperty(name='Game Files', default='DEFAULT', items=(
        ('DEFAULT', 'Default Game', "The game as Valve ships it: the mods in Deadlock's addons folders are left out "
                                    'for the session'),
        ('MODS', 'With Mods', "Your installed mods stay on (Deadlock's addons folders), so modded heroes, maps and "
                              'effects show as in your game'),
    ))

    def invoke(self, context, event):
        if bpy.app.online_access:
            mapversions.refresh(_maps_root())
        return context.window_manager.invoke_props_dialog(self, width=START_DIALOG_WIDTH, confirm_text='Start')

    def _note(self, context, layout, text):
        uitext.label(context, layout, text, icon='INFO', width=START_DIALOG_WIDTH)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        col = layout.column()
        col.prop(self, 'map')
        col.prop(self, 'version')
        notes = col.column(align=True)
        entry = mapversions.find(self.version)
        if self.version == 'CUSTOM':
            self._note(context, notes, 'Start opens a file browser for the .vpk')
        elif entry and not mapversions.downloaded(_maps_root(), entry):
            self._note(context, notes, f'Downloads {entry["size"] / 1e6:.0f} MB first')
        if not bpy.app.online_access:
            self._note(context, notes, 'Other versions need Allow Online Access (Preferences > System)')
        elif mapversions.manifest_state():
            self._note(context, notes, f'Other versions: {mapversions.manifest_state()}')
        col.prop(self, 'resolution')
        col.prop(self, 'mods')

    def execute(self, context):
        game = game_dir()
        if not game or not os.path.isdir(game):
            self.report({'ERROR'}, 'Deadlock not found (set its folder in the add-on preferences)')
            return {'CANCELLED'}
        if self.version == 'CUSTOM':
            # a file path in a props dialog can't open the file browser (Blender T91656): a second operator does
            bpy.ops.dlr.game_start_custom('INVOKE_DEFAULT', map=self.map, resolution=self.resolution,
                                          mods=self.mods)
            return {'FINISHED'}
        entry = mapversions.find(self.version)
        if entry is None:
            return start_session(self, game, self.map, self.resolution, self.mods)
        root = _maps_root()
        if not mapversions.downloaded(root, entry) and not bpy.app.online_access:
            self.report({'ERROR'}, 'Downloading a map version needs Allow Online Access (Preferences > System)')
            return {'CANCELLED'}
        return start_session(self, game, entry['map'], self.resolution, self.mods,
                             map_fetch=lambda progress: mapversions.download(root, entry, progress),
                             snow_off=entry.get('snow') is False)


class DLR_OT_game_start_custom(bpy.types.Operator):
    bl_idname = 'dlr.game_start_custom'
    bl_label = 'Start with Map'
    bl_description = ('Start Deadlock with a map .vpk of your own: another build of the Hideout or Midtown, or a '
                      'different map, mounted for this session only')
    bl_options = {'INTERNAL'}

    filepath: bpy.props.StringProperty(subtype='FILE_PATH')
    filter_glob: bpy.props.StringProperty(default='*.vpk', options={'HIDDEN'})
    map: bpy.props.StringProperty(options={'HIDDEN'})
    resolution: bpy.props.StringProperty(options={'HIDDEN'})
    mods: bpy.props.StringProperty(options={'HIDDEN'})

    def invoke(self, context, event):
        if not self.filepath:
            # else Blender fills the name field with the open .blend's name
            self.filepath = os.path.join(game_dir() or '', 'citadel', 'maps', '')
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        game = game_dir()
        if not game or not os.path.isdir(game):
            self.report({'ERROR'}, 'Deadlock not found (set its folder in the add-on preferences)')
            return {'CANCELLED'}
        path = bpy.path.abspath(self.filepath)
        slug = mapversions.map_slug(path)
        if slug is None:
            self.report({'ERROR'}, f'{os.path.basename(path)} is not a map .vpk (no maps/<name>/world.vwrld_c '
                                   'in it)')
            return {'CANCELLED'}
        if os.path.normcase(os.path.abspath(path)) == os.path.normcase(
                os.path.abspath(os.path.join(game, 'citadel', 'maps', f'{slug}.vpk'))):
            path = None  # the game's own file: nothing to mount
        if slug != self.map:
            self.report({'INFO'}, f'{os.path.basename(self.filepath)} holds {slug}: starting on that map')
        return start_session(self, game, slug, self.resolution or '1080', self.mods or 'DEFAULT', map_file=path)


class DLR_OT_game_quit(bpy.types.Operator):
    bl_idname = 'dlr.game_quit'
    bl_label = 'Quit Deadlock'
    bl_description = 'Quit the Deadlock session started from Blender and restore your game settings'

    def execute(self, context):
        gamerender.quit_game()
        return {'FINISHED'}


# Which Deadlock is running, for the panel's Start/Connect choice. Linux reads /proc in about 2 ms, right in the
# draw. Windows needs a PowerShell call (about a second), so a thread reads it, first when the add-on loads so the
# panel has it when opened. The poll stops once the panel hasn't been drawn for a while.
GAME_STATE_UNREAD = 'unread'
_game_state = {'value': GAME_STATE_UNREAD, 'checked': 0.0, 'busy': False, 'drawn': 0.0, 'shown': None}
GAME_STATE_INTERVAL = 2.0


def _read_game_state(game):
    try:
        value = gamelaunch.game_state(game)
    except OSError:
        value = None
    _game_state.update(value=value, checked=time.time(), busy=False)


def _refresh_game_state():
    if _game_state['busy'] or time.time() - _game_state['checked'] < GAME_STATE_INTERVAL:
        return
    if os.name == 'nt':
        _game_state['busy'] = True
        threading.Thread(target=_read_game_state, args=(game_dir(),), daemon=True).start()
    else:
        _read_game_state(game_dir())


def _game_state_poll():
    if time.time() - _game_state['drawn'] > 3 * GAME_STATE_INTERVAL:
        return None
    _refresh_game_state()
    if _game_state['value'] != _game_state['shown']:
        gamerender._redraw_properties()
    return 0.5


def running_game_state():
    """gamelaunch.game_state, or GAME_STATE_UNREAD until the first read on Windows. Kept fresh while a panel asks."""
    _game_state['drawn'] = time.time()
    _refresh_game_state()
    if not bpy.app.timers.is_registered(_game_state_poll):
        bpy.app.timers.register(_game_state_poll, first_interval=0.5)
    _game_state['shown'] = _game_state['value']
    return _game_state['shown']


class DLR_OT_game_reload_map(bpy.types.Operator):
    bl_idname = 'dlr.game_reload_map'
    bl_label = 'Reload Map'
    bl_description = ('Load the map again: everything on it comes back as at the start of a match (Patrons, Walkers, '
                      'Guardians, Mid-boss), then the Map menu\'s choices apply again and rigs, models and lights '
                      'are spawned again. Takes 10-15 s')

    @classmethod
    def poll(cls, context):
        lk = gamerender._link
        return lk is not None and lk.running and gamerender._reload is None

    def execute(self, context):
        lk = gamerender._link
        name = lk.map_name()
        if not name:
            self.report({'ERROR'}, 'could not tell which map the game has loaded')
            return {'CANCELLED'}
        setup = lk.launch_setup
        if not setup and name != 'dl_hideout':
            setup = gamelaunch.CONSOLE_MAP_SETUP
        lk.load(f'map {name}')
        reconnect_after_load(lk, name, setup)
        return {'FINISHED'}


MAPS = (('dl_hideout', 'Hideout'), ('dl_midtown', 'Midtown'))


class DLR_OT_game_change_map(bpy.types.Operator):
    bl_idname = 'dlr.game_change_map'
    bl_label = 'Change Map'
    bl_description = ('Load another map in the connected game, leaving a replay or live match. Rigs, models and '
                      'lights are spawned again and the map collision follows. Takes 20-60 s')
    DETAIL = ('Leaves a replay or live match. Rigs, models and lights are spawned again and the map collision '
              'follows. Takes 20-60 s')

    map: bpy.props.EnumProperty(name='Map', items=[(m, title, '') for m, title in MAPS])
    empty: bpy.props.BoolProperty(
        name='Empty Map', default=False, options={'SKIP_SAVE'},
        description='Keep the map\'s own NPCs, bosses and pickups out (the Map menu), for a replay bake')

    @classmethod
    def poll(cls, context):
        lk = gamerender._link
        return lk is not None and lk.running and gamerender._reload is None

    @classmethod
    def description(cls, context, properties):
        lk = gamerender._link
        if lk is not None and lk.replay is not None and properties.map == lk.loaded_map:
            if properties.empty:
                return (f'Load the {dict(MAPS)[properties.map]} as a normal match without its troopers, bosses, '
                        f'camps or pickups (the Map menu brings them back), with the baked rigs as puppets. '
                        f'Takes 20-60 s')
            return (f'Load the {dict(MAPS)[properties.map]} as a normal match, with the baked rigs as puppets. '
                    f'Rigs, models and lights are spawned again. Takes 20-60 s')
        return f'Load the {dict(MAPS)[properties.map]} in the connected game. {cls.DETAIL}'

    def execute(self, context):
        from . import replay
        lk = gamerender._link
        if self.empty:
            # applied by the connect after the load (world_off); the replay's own NPCs are about to go anyway
            context.scene.dlr_game_world = set()
            context.scene.dlr_game_urn = False
        replay.stop_watching()
        setup = () if self.map == 'dl_hideout' else gamelaunch.CONSOLE_MAP_SETUP
        lk.replay = None
        lk.load(f'map {self.map}')
        reconnect_after_load(lk, dict(MAPS)[self.map], setup)
        return {'FINISHED'}


class DLR_PT_game_world(bpy.types.Panel):
    # a popover rather than a menu: a menu closes on the first click, this stays open for picking several
    bl_label = 'In the Game'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'HEADER'

    def draw(self, context):
        col = self.layout.column(align=True)
        for gid, label, _desc, *_ in WORLD_GROUPS:
            if gid != URN:
                col.prop_enum(context.scene, 'dlr_game_world', gid, text=label)
        col.prop(context.scene, 'dlr_game_urn', toggle=True)
        col.prop(context.scene, 'dlr_game_ziplines', toggle=True)
        lk = gamerender._link
        if lk and lk.needs_reload:
            self.layout.operator(DLR_OT_game_reload_map.bl_idname, icon='FILE_REFRESH')


class DLR_OT_game_use_engine(bpy.types.Operator):
    bl_idname = 'dlr.game_use_engine'
    bl_label = 'Show the Game in the Viewport'
    bl_description = ('Switch the render engine to Deadlock (game): the viewport shows the game, and rigs, models '
                      'and lights are put in it')

    def execute(self, context):
        context.scene.render.engine = ENGINE_ID
        show_game_in_viewports(context)
        return {'FINISHED'}


class DLR_OT_game_disconnect(bpy.types.Operator):
    bl_idname = 'dlr.game_disconnect'
    bl_label = 'Disconnect'

    def execute(self, context):
        gamerender.disconnect()
        return {'FINISHED'}


class DLR_OT_game_pose_rig(bpy.types.Operator):
    bl_idname = 'dlr.game_pose_rig'
    bl_label = 'Pose in Game'
    bl_description = ('Spawn the selected rig\'s hero in the game and pose it from the rig: the game draws and lights '
                      'it (viewport and F12), and it follows keyframes and posing. Visible rigs are added by '
                      'themselves; this brings back one taken out of the game')

    @classmethod
    def poll(cls, context):
        lk = gamerender._link
        if lk is None or not lk.running or lk.poses is None:
            return False
        obj = context.active_object
        if prop_model(obj) or wants_game_mesh(obj):
            return obj.name not in lk.props
        if wants_game_light(obj):
            return obj.name not in lk.lights
        arm = puppet_armature(obj)
        return arm is not None and arm.name not in lk.puppets

    def execute(self, context):
        lk = gamerender._link
        obj = context.active_object
        if prop_model(obj) or wants_game_mesh(obj) or wants_game_light(obj):
            lk.declined.discard(obj.name)
            # Spawned with the next viewport or render update.
            obj.update_tag()
            return {'FINISHED'}
        arm = puppet_armature(obj)
        lk.declined.discard(arm.name)
        try:
            lk.add_puppet(arm)
            lk.send_poses(context.evaluated_depsgraph_get())
        except (OSError, ValueError, TimeoutError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        # Hide the rig's own meshes from the overlay.
        arm.update_tag()
        return {'FINISHED'}


class DLR_OT_game_unpose_rig(bpy.types.Operator):
    bl_idname = 'dlr.game_unpose_rig'
    bl_label = 'Remove from Game'
    bl_description = ('Remove it from the game. A game model\'s empty (Add Game Model) is deleted from the scene too; '
                      'rigs and lights stay in Blender')
    bl_options = {'REGISTER', 'UNDO'}

    armature: bpy.props.StringProperty()

    @classmethod
    def description(cls, context, properties):
        lk = gamerender._link
        what = ''
        if lk:
            name = properties.armature
            if name in lk.puppets:
                what = f'{os.path.basename(lk.puppets[name].model)}, entity {lk.puppets[name].entity}'
            elif name in lk.props:
                what = f'{os.path.basename(lk.props[name].model)}, entity {lk.props[name].entity}'
            elif name in lk.lights:
                what = f'{lk.lights[name].spec[0]}, entity {lk.lights[name].entity}'
        return f'{cls.bl_description}.\n{what}' if what else cls.bl_description

    def execute(self, context):
        lk = gamerender._link
        puppet = lk.puppets.get(self.armature) if lk else None
        prop = lk.props.get(self.armature) if lk else None
        light = lk.lights.get(self.armature) if lk else None
        if puppet or prop or light:
            lk.declined.add(self.armature)
            if puppet:
                lk.remove_puppet(puppet)
            elif prop:
                lk.remove_prop(prop)
            else:
                lk.lights.remove(light)
            arm = bpy.data.objects.get(self.armature)
            if arm and prop and arm.type == 'EMPTY' and not arm.children:
                lk.declined.discard(arm.name)
                bpy.data.objects.remove(arm)
            elif arm:
                arm.update_tag()
        return {'FINISHED'}


class DLR_OT_game_add_model(bpy.types.Operator):
    bl_idname = 'dlr.game_add_model'
    bl_label = 'Add Game Model'
    bl_description = ('Add a game model at the 3D cursor (any vmdl in the game files, e.g. props/barrel_03): an empty '
                      'that the game draws the model at. Outside the Deadlock render engine its meshes and materials '
                      'are imported under the empty too, for Cycles and EEVEE. Move, turn and scale the empty. Any '
                      'object with a dlr_game_model property works the same way')
    bl_options = {'REGISTER', 'UNDO'}

    model: bpy.props.StringProperty(name='Model', description='Game model path, e.g. props/barrel_03 or '
                                    'models/props/barrel_03.vmdl. Type words of the name to search the game\'s '
                                    'models',
                                    search=lambda self, context, text: search_game_models(text))
    meshes: bpy.props.BoolProperty(name='Import Meshes', description='Import the model\'s meshes and materials '
                                   'under the empty (on by default outside the Deadlock render engine). The game '
                                   'draws its own model, so they stay out of the game', options={'SKIP_SAVE'})

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=600)

    def execute(self, context):
        path = game_model_path(self.model)
        if not path:
            self.report({'ERROR'}, 'no model path given')
            return {'CANCELLED'}
        if not self.properties.is_property_set('meshes'):
            self.meshes = context.scene.render.engine != ENGINE_ID
        if modelgeo.short_path(path) in bridgebuffs.BUFFS:
            return self._add_buff(context, modelgeo.short_path(path))
        # made first so it gets the model's name, not an imported armature
        obj = bpy.data.objects.new(os.path.splitext(os.path.basename(path))[0], None)
        obj.empty_display_type = 'ARROWS'
        obj.empty_display_size = 0.5
        obj[PROP_KEY] = path
        obj.location = context.scene.cursor.location
        context.collection.objects.link(obj)
        imported = []
        if self.meshes:
            from . import modelimport
            if context.window:
                context.window.cursor_set('WAIT')
            try:
                imported = modelimport.import_model(modelgeo.short_path(path), game_dir())
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                bpy.data.objects.remove(obj)
                self.report({'ERROR'}, f'import failed: {error}')
                return {'CANCELLED'}
            finally:
                if context.window:
                    context.window.cursor_set('DEFAULT')
        for child in imported:
            if child.parent is None:
                child.parent = obj
            if child.type in MESH_TYPES:
                setattr(child, MESH_KEY, False)
        for other in context.selected_objects:
            other.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return {'FINISHED'}

    def _add_buff(self, context, buff):
        try:
            obj = bridgebuffs.add(context, buff, game_dir(), self.meshes)
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
            self.report({'ERROR'}, f'import failed: {error}')
            return {'CANCELLED'}
        for other in context.selected_objects:
            other.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return {'FINISHED'}


class DLR_OT_game_add_light(bpy.types.Operator):
    bl_idname = 'dlr.game_add_light'
    bl_label = 'Add Game Light'
    bl_description = ('Add a spot light at the 3D cursor that the game draws too, shadows included. Any spot, point '
                      'or area light with "Light in Game" on works the same way. Moves reach the game a server tick '
                      'later; other changes (energy, colour, cone, size, shadow) spawn the game light again')
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        data = bpy.data.lights.new('Game Light', 'SPOT')
        data.energy = 1000.0
        data.spot_size = math.radians(60)
        data.spot_blend = 0.25
        obj = bpy.data.objects.new('Game Light', data)
        setattr(obj, LIGHT_KEY, True)
        obj.location = context.scene.cursor.location
        context.collection.objects.link(obj)
        for other in context.selected_objects:
            other.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return {'FINISHED'}


class DLR_OT_game_pause(bpy.types.Operator):
    bl_idname = 'dlr.game_pause'
    bl_label = 'Pause Game'
    bl_description = ('Stop the game clock so effects, animation and NPCs hold still between renders and in the '
                      'viewport. F12 and animation renders still step it by the frame time')

    @classmethod
    def poll(cls, context):
        lk = gamerender._link
        return lk is not None and lk.running and lk.poses is not None

    def execute(self, context):
        lk = gamerender._link
        state = lk.set_paused(not lk.paused)
        if state is not None and not state['available']:
            lk.paused = False
            self.report({'ERROR'}, 'the bridge has no game clock (bridge.log: cvars not found)')
            return {'CANCELLED'}
        return {'FINISHED'}


class DLR_PT_game_render(bpy.types.Panel):
    bl_label = 'Deadlock Game'
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'render'
    COMPAT_ENGINES = {ENGINE_ID}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES

    def draw(self, context):
        col = self.layout.column()
        lk = gamerender._link
        if lk and lk.running:
            uitext.label(context, col, f'Connected (port {lk.port})', icon='LINKED')
        else:
            col.label(text='Not connected', icon='UNLINKED')
        uitext.label(context, col, 'The game controls are in the 3D view sidebar: Deadlock Rigs > Game', icon='INFO')
        col.separator()
        col.label(text='Render Resolution')
        col.prop(context.scene, 'dlr_game_render_size', text='')
        col.label(text='Colour')
        col.prop(context.scene, 'dlr_game_colour', text='')


def _draw_in_game(context, layout, lk):
    """What Blender put in the game, in folding groups. A rig's own meshes count under the rig: a hero can bring
    a dozen, an imported car a hundred."""
    rig_meshes = {}
    models = []
    for name, prop in lk.props.items():
        if prop.skin in lk.puppets:
            rig_meshes[prop.skin] = rig_meshes.get(prop.skin, 0) + 1
        else:
            models.append(name)
    rigs = [(name, f'{name} ({rig_meshes[name]} meshes)' if name in rig_meshes else name) for name in lk.puppets]
    groups = (('dlr_game_list_rigs', 'Rigs', 'OUTLINER_OB_ARMATURE', rigs),
              ('dlr_game_list_models', 'Models', 'MESH_CUBE', [(n, n) for n in sorted(models)]),
              ('dlr_game_list_lights', 'Lights', 'LIGHT', [(n, n) for n in lk.lights]))
    wm = context.window_manager
    for key, title, icon, rows in groups:
        if not rows:
            continue
        open_ = getattr(wm, key)
        header = layout.row()
        header.alignment = 'LEFT'
        header.prop(wm, key, text=f'{title} in the game ({len(rows)})', emboss=False,
                    icon='DISCLOSURE_TRI_DOWN' if open_ else 'DISCLOSURE_TRI_RIGHT')
        if not open_:
            continue
        for name, text in rows:
            row = uitext.label(context, layout, text, icon=icon, buttons=1)
            row.operator(DLR_OT_game_unpose_rig.bl_idname, text='', icon='X').armature = name


class DLR_PT_game_motion_blur(bpy.types.Panel):
    bl_label = 'Motion Blur'
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'render'
    bl_options = {'DEFAULT_CLOSED'}
    COMPAT_ENGINES = {ENGINE_ID}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES

    def draw_header(self, context):
        self.layout.prop(context.scene.render, 'use_motion_blur', text='')

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        render = context.scene.render
        layout.active = render.use_motion_blur
        col = layout.column()
        col.prop(render, 'motion_blur_position', text='Position')
        col.prop(render, 'motion_blur_shutter')
        col.prop(context.scene.eevee, 'motion_blur_steps', text='Steps')
        steps = motion_blur_steps(context.scene)
        uitext.label(context, col, f'{steps} game captures per frame (F12 only)', icon='INFO')


class DLR_PT_game_motion_blur_curve(bpy.types.Panel):
    bl_label = 'Shutter Curve'
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'render'
    bl_parent_id = 'DLR_PT_game_motion_blur'
    bl_options = {'DEFAULT_CLOSED'}
    COMPAT_ENGINES = {ENGINE_ID}

    def draw(self, context):
        layout = self.layout
        render = context.scene.render
        layout.active = render.use_motion_blur
        layout.template_curve_mapping(render, 'motion_blur_shutter_curve')
        row = layout.row(align=True)
        for shape, icon in (('SMOOTH', 'SMOOTHCURVE'), ('ROUND', 'SPHERECURVE'), ('ROOT', 'ROOTCURVE'),
                            ('SHARP', 'SHARPCURVE'), ('LINE', 'LINCURVE'), ('MAX', 'NOCURVE')):
            row.operator('render.shutter_curve_preset', icon=icon, text='').shape = shape


class DLR_PT_game_passes(bpy.types.Panel):
    bl_label = 'Passes'
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'view_layer'
    COMPAT_ENGINES = {ENGINE_ID}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        col = layout.column()
        col.prop(context.view_layer, 'use_pass_z')
        col.prop(context.view_layer, 'use_pass_mist')
        col.prop(context.view_layer, 'use_pass_normal')
        uitext.label(context, col, 'From the game\'s depth and normals (F12 only). Mist settings: World tab',
                     icon='INFO')
        col = layout.column(heading='Light')
        col.prop(context.view_layer, 'use_pass_emit', text='Emission')
        uitext.label(context, col, 'What glows (effects, self-illumination), in Scene Linear units', icon='INFO')
        col = layout.column(heading='Layers')
        for name in RENDER_LAYERS:
            col.prop(context.view_layer, f'dlr_game_layer_{name.lower()}')
            if name == 'Characters':
                col.prop(context.view_layer, 'dlr_game_layer_each_character')
        layout.prop(context.view_layer, 'dlr_game_viewport_layer', text='Viewport')
        col = layout.column(heading='Cryptomatte')
        col.prop(context.view_layer, 'use_pass_cryptomatte_object', text='Object')
        col.prop(context.view_layer, 'use_pass_cryptomatte_material', text='Material')
        col.prop(context.view_layer, 'use_pass_cryptomatte_asset', text='Asset')
        col.prop(context.view_layer, 'pass_cryptomatte_depth', text='Levels')
        uitext.label(context, col, 'IDs from the Blender objects where they line up with the game\'s depth; the '
                                   'rest of the game frame is one "Deadlock world" ID', icon='INFO')


class DLR_PT_game(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Deadlock Rigs'
    bl_label = 'Game'
    bl_parent_id = 'DLR_PT_main'
    bl_order = 2

    def draw(self, context):
        session = gamerender._session
        col = self.layout.column()
        lk = gamerender._link
        if lk and lk.running and context.scene.render.engine != ENGINE_ID:
            col.operator(DLR_OT_game_use_engine.bl_idname, icon='RESTRICT_RENDER_OFF')
        if lk and lk.running:
            uitext.label(context, col, f'Connected (port {lk.port})', icon='LINKED')
            uitext.label(context, col, 'Camera: bridge (free camera)' if lk.bridge else
                         'Camera: console (moves the hero; start the session with --bridge for a free camera)')
            if lk.stream:
                w, h = lk.stream.size
                uitext.label(context, col, f'Streaming the game window ({w}x{h})')
            elif lk.frame:
                uitext.label(context, col, f'Screenshot mode: frame {lk.frame[2]}, {lk.timing * 1000:.0f} ms')
            if not lk.stream and lk.frames_error:
                uitext.label(context, col, f'No game frames: {lk.frames_error}', icon='ERROR')
            if lk.outside:
                uitext.label(context, col, 'View is outside the play area', icon='ERROR')
            row = col.row(align=True)
            shown = len(WORLD_GROUPS) - len(world_off(context.scene)) + context.scene.dlr_game_ziplines
            row.popover('DLR_PT_game_world', text=f'Map: {shown}/{len(WORLD_GROUPS) + 1} in the game', icon='WORLD')
            row.operator(DLR_OT_game_reload_map.bl_idname, text='', icon='FILE_REFRESH')
            others = [(m, title) for m, title in MAPS if m != lk.loaded_map]
            row = uitext.buttons(context, col, *(f'Load {title}' for _m, title in others))
            for m, title in others:
                row.operator(DLR_OT_game_change_map.bl_idname, text=f'Load {title}', icon='WORLD').map = m
            if lk.needs_reload:
                col.operator(DLR_OT_game_reload_map.bl_idname, icon='FILE_REFRESH')
            if lk.poses and lk.replay is None:  # a replay's clock follows the timeline
                col.operator(DLR_OT_game_pause.bl_idname, text='Resume Game' if lk.paused else 'Pause Game',
                             icon='PLAY' if lk.paused else 'PAUSE', depress=lk.paused)
            if lk.poses:
                arm = puppet_armature(context.active_object)
                if arm is not None and arm.name in lk.declined:
                    col.operator(DLR_OT_game_pose_rig.bl_idname, icon='ARMATURE_DATA')
                obj = context.active_object
                if (prop_model(obj) or wants_game_mesh(obj)) and obj.name in lk.declined and obj.name not in lk.late:
                    col.operator(DLR_OT_game_pose_rig.bl_idname, text='Show in Game', icon='MESH_CUBE')
                if wants_game_light(obj) and obj.name in lk.declined:
                    col.operator(DLR_OT_game_pose_rig.bl_idname, text='Show in Game', icon='LIGHT')
                _draw_in_game(context, col, lk)
                for name, late in lk.late.items():
                    if late.kind == 'prop' and late.entity is not None and late.until == float('inf'):
                        away = f' ({late.distance:.0f} m away)' if late.distance is not None else ''
                        uitext.label(context, col, f'{name}: shows once the view gets near it{away}', icon='TIME')
                col.operator('dlr.game_model_browser', icon='ADD')
                col.operator('dlr.game_effect_browser', icon='PARTICLES')
                col.operator(DLR_OT_game_add_light.bl_idname, icon='LIGHT_SPOT')
            _object_toggles(context, col)
            row = uitext.buttons(context, col, DLR_OT_game_disconnect.bl_label,
                                 *([DLR_OT_game_quit.bl_label] if session else []))
            row.operator(DLR_OT_game_disconnect.bl_idname)
            if session:
                row.operator(DLR_OT_game_quit.bl_idname, icon='QUIT')
        elif gamerender._reload is not None:
            reload = gamerender._reload
            uitext.label(context, col, f'Reloading {reload["map"]} ({time.time() - reload["since"]:.0f} s)',
                         icon='TIME')
        elif session and not session.error and not session.ready.is_set():
            uitext.label(context, col, session.status, icon='TIME')
        else:
            state = running_game_state()
            if state == 'bridge':
                col.operator(DLR_OT_game_connect.bl_idname, icon='UNLINKED')
            elif state in ('secure', 'nobridge'):
                why = 'without -insecure' if state == 'secure' else 'without the camera bridge'
                uitext.label(context, col, f'Deadlock is running {why}. Close it so Start can relaunch it with '
                             '-insecure and the bridge', icon='ERROR')
                row = col.row()
                row.enabled = False
                row.operator(DLR_OT_game_start.bl_idname, icon='PLAY')
            elif state == 'none':
                col.operator(DLR_OT_game_start.bl_idname, icon='PLAY')
            elif state == GAME_STATE_UNREAD:
                col.label(text='Looking for Deadlock', icon='TIME')
            else:
                row = uitext.buttons(context, col, DLR_OT_game_start.bl_label, DLR_OT_game_connect.bl_label)
                row.operator(DLR_OT_game_start.bl_idname, icon='PLAY')
                row.operator(DLR_OT_game_connect.bl_idname, icon='UNLINKED')
            col.operator('dlr.game_model_browser', icon='ADD')
            col.operator('dlr.game_effect_browser', icon='PARTICLES')
            col.operator(DLR_OT_game_add_light.bl_idname, icon='LIGHT_SPOT')
            _object_toggles(context, col)
        if session and session.error:
            uitext.label(context, col, session.error, icon='ERROR')
        if lk and lk.error:
            uitext.label(context, col, lk.error, icon='ERROR')
        if (lk and (lk.error or (not lk.stream and lk.frames_error))) or (session and session.error):
            uitext.label(context, col, f'Log: {gamelaunch.log_path()}')


def _npr_meshable(obj):
    return (obj.type in MESH_TYPES and getattr(obj, MESH_KEY) and 'dl_effect' not in obj
            and rig_mesh_owner(obj) is None)


def npr_targets(context):
    """Meshes Hero Shading applies to when the active object isn't one: the selected ones and those under selected
    empties and armatures (an imported glTF/FBX makes its root empty or armature active)."""
    found = {}
    for obj in context.selected_objects or ([context.active_object] if context.active_object else []):
        for o in (obj, *obj.children_recursive):
            if _npr_meshable(o):
                found[o.name] = o
    return list(found.values())


def _object_toggles(context, col):
    obj = context.active_object
    if obj is not None and obj.type == 'LIGHT':
        col.prop(obj, LIGHT_KEY)
        if getattr(obj, LIGHT_KEY):
            col.prop(obj, LIGHT_FOG_KEY)
        return
    if gamevolume.is_volume_source(obj):
        col.prop(obj, VOLUME_KEY)
        if getattr(obj, VOLUME_KEY):
            col.prop(obj, 'dlr_game_volume_density')
            col.prop(obj, 'dlr_game_volume_resolution')
            col.prop(obj, 'dlr_game_volume_ambient')
        return
    if obj is not None and obj.type in MESH_TYPES:
        if 'dl_effect' in obj:
            return
        col.prop(obj, MESH_KEY)
        if _npr_meshable(obj):
            col.prop(obj, NPR_KEY)
        return
    if obj is not None and obj.type == 'ARMATURE' and obj.get('dlrig'):
        col.prop(obj, RIG_MESH_KEY)
        return
    if obj is not None and obj.get(EFFECT_ADDED_KEY):
        from . import gameeffects
        gameeffects.draw_object(context, col, obj)
        return
    targets = npr_targets(context)
    if targets:
        on = all(getattr(o, NPR_KEY) for o in targets)
        col.operator(DLR_OT_game_hero_shading.bl_idname, icon='CHECKBOX_HLT' if on else 'CHECKBOX_DEHLT',
                     depress=on)


def _mesh_toggled(obj, _context):
    lk = gamerender._link
    if lk:
        lk.declined.discard(obj.name)
    # Sends it (or takes it out) with the next viewport update.
    obj.update_tag()


def _npr_toggled(obj, _context):
    lk = gamerender._link
    mesh = lk.meshes.get(obj.name) if lk else None
    if mesh is not None:
        # new materials, so a new model: live vertices can't carry it
        mesh.changed_at, mesh.rebuild = time.time(), True
    obj.update_tag()


class DLR_OT_game_hero_shading(bpy.types.Operator):
    bl_idname = 'dlr.game_hero_shading'
    bl_label = 'Hero Shading'
    bl_description = ('The game lights the selected meshes (and the meshes under selected empties and armatures) '
                      'like a hero: toon light, rim light, dark outline. Click again to light them like map props')
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return bool(npr_targets(context))

    def execute(self, context):
        targets = npr_targets(context)
        on = not all(getattr(o, NPR_KEY) for o in targets)
        for obj in targets:
            if getattr(obj, NPR_KEY) != on:
                setattr(obj, NPR_KEY, on)
        return {'FINISHED'}


def _rig_meshes_toggled(arm, _context):
    lk = gamerender._link
    if lk:
        lk.declined.discard(arm.name)
    for obj in bpy.data.objects:
        if obj.type in MESH_TYPES and puppet_armature(obj) is arm:
            obj.update_tag()
    arm.update_tag()


def _view_menu(self, context):
    lk = gamerender._link
    if context.scene.render.engine != ENGINE_ID and lk is not None and lk.running:
        self.layout.operator(DLR_OT_game_plate.bl_idname, icon='IMAGE_BACKGROUND')


CLASSES = (DLR_OT_game_connect, DLR_OT_game_disconnect, DLR_OT_game_start,
           DLR_OT_game_start_custom, DLR_OT_game_quit,
           DLR_OT_game_pause, DLR_OT_game_add_model, DLR_OT_game_add_light,
           DLR_OT_game_pose_rig, DLR_OT_game_unpose_rig, DLR_PT_game_render, DLR_PT_game_motion_blur,
           DLR_PT_game_motion_blur_curve, DLR_PT_game_passes, DLR_PT_game,
           DLR_OT_game_use_engine, DLR_OT_game_plate, DLR_OT_game_reload_map, DLR_OT_game_change_map, DLR_PT_game_world,
           DLR_OT_game_hero_shading)


# Blender panels list the engines they show for; a custom engine has to add itself. Output settings (format,
# frame range, output path, encoding), object data (camera lens, mesh, light), physics (cloth, collision, fluid,
# soft and rigid body, fields) and particles are engine independent.
SHARED_PANEL_CONTEXTS = {'output', 'data', 'physics', 'particle'}


# The Workbench light panel only has the light type; EEVEE's have colour, power, radius, shadow and the spot cone,
# everything a game light is made from.
LIGHT_PANELS_SKIPPED = {'DATA_PT_light', 'NODE_DATA_PT_light'}
LIGHT_PANELS_EEVEE = ('DATA_PT_EEVEE_light', 'DATA_PT_EEVEE_light_distance', 'DATA_PT_EEVEE_light_shadow')
# A mesh in the game takes its materials' base colour or image; these list EEVEE but not BLENDER_RENDER.
MATERIAL_PANELS_EEVEE = ('EEVEE_MATERIAL_PT_context_material', 'EEVEE_MATERIAL_PT_surface')
# F12 renders blur the game frame by the game's depth with these (addon/dof.py).
CAMERA_PANELS_DOF = ('DATA_PT_camera_dof', 'DATA_PT_camera_dof_aperture')
# The Mist pass (DLR_PT_game_passes) reads the world's mist start, depth and falloff.
WORLD_PANELS_EEVEE = ('EEVEE_WORLD_PT_mist',)
# Film > Transparent (Workbench's panel has only that) and the view transform: F12 results are linear, so AgX
# washes the game frame out unless the user can pick Standard here.
RENDER_PANELS = ('RENDER_PT_opengl_film', 'RENDER_PT_color_management', 'RENDER_PT_color_management_working_space',
                 'RENDER_PT_color_management_white_balance', 'RENDER_PT_color_management_curves',
                 'RENDER_PT_color_management_advanced')


def _registered_panels():
    # Not dir(bpy.types): getattr on every name makes Blender build a type for other add-ons' classes too, and a
    # broken one (user report: Diffeomorphic's DAZ_UL_CustomMorphs) errors "subtype could not be generated".
    stack, seen = list(bpy.types.Panel.__subclasses__()), set()
    while stack:
        cls = stack.pop()
        if cls in seen:
            continue
        seen.add(cls)
        stack.extend(cls.__subclasses__())
        if cls.is_registered:
            yield getattr(cls, 'bl_idname', cls.__name__), cls


def _shared_panels():
    for name, panel in _registered_panels():
        engines = getattr(panel, 'COMPAT_ENGINES', None)
        if (isinstance(engines, set) and 'BLENDER_RENDER' in engines and name not in LIGHT_PANELS_SKIPPED
                and getattr(panel, 'bl_context', None) in SHARED_PANEL_CONTEXTS):
            yield panel
    for name in (LIGHT_PANELS_EEVEE + MATERIAL_PANELS_EEVEE + CAMERA_PANELS_DOF + WORLD_PANELS_EEVEE
                 + RENDER_PANELS):
        panel = getattr(bpy.types, name, None)
        if panel is not None and isinstance(getattr(panel, 'COMPAT_ENGINES', None), set):
            yield panel


def _world_changed(scene, _context):
    lk = gamerender._link
    if lk and lk.running and lk.world_off != world_off(scene):
        lk.set_world(world_off(scene))
    if lk and lk.running and lk.classes_off != classes_off(scene):
        try:
            lk.set_classes_off(classes_off(scene))
        except (OSError, TimeoutError) as error:
            lk.error = f'ziplines: {error}'


LAYER_DESCRIPTIONS = {
    'World': 'A pass with only the map in the frame: no characters or effects (F12 only)',
    'Characters': 'A pass with only heroes, NPCs and animated props, transparent around them (F12 only)',
    'Effects': 'A pass with only particle effects over black, alpha 0: Alpha Over or Add puts them on top '
               '(F12 only)',
    SHADOW_LAYER: 'What the characters\' shadows darken on the map, white elsewhere: Multiply it over the World '
                  'layer (F12 only)',
}


LIVE_LAYER_DESCRIPTIONS = {
    'World': 'Only the map, live',
    'Characters': 'Only heroes, NPCs and animated props, live, over black. The map\'s sky is animated too, so it '
                  'shows here (F12 cuts it out)',
    'Effects': 'Only particle effects, live, over black (no alpha in the viewport)',
}


def _layers_changed(view_layer, _context):
    view_layer.update_render_passes()


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    if os.name == 'nt':
        bpy.app.timers.register(_refresh_game_state, first_interval=0.0)
    for key, default in (('rigs', True), ('models', False), ('lights', True)):
        setattr(bpy.types.WindowManager, f'dlr_game_list_{key}', bpy.props.BoolProperty(
            default=default, description='Show or fold the list'))
    bpy.types.Scene.dlr_game_render_size = bpy.props.EnumProperty(
        name='Game Resolution', default='OUTPUT',
        description='The size the game draws F12 and animation renders at. Any size, also bigger than the screen',
        items=(('OUTPUT', 'Output Size', 'The game draws at the output resolution when it is bigger than the game '
                                         'window; smaller outputs are averaged down from the window\'s frames'),
               ('DOUBLE', 'Twice Output', 'The game draws at twice the output resolution, averaged down: smoother '
                                          'edges, slower, more video memory'),
               ('WINDOW', 'Game Window', 'The game draws at its window\'s size, scaled to the output')))
    bpy.types.Scene.dlr_game_colour = bpy.props.EnumProperty(
        name='Game Colour', default='DISPLAY',
        description='What the Combined pass of F12 and animation renders holds',
        items=(('DISPLAY', 'Game Picture', 'The frame the game shows: exposed, bloomed, vignetted and tonemapped'),
               ('LINEAR', 'Scene Linear', 'The game\'s HDR scene before its exposure, bloom, vignette and tonemap, '
                                          'for EXR and grading. Same scale as the add-on\'s Blender map renders: '
                                          'the Game Look compositor turns it into the game\'s picture')))
    bpy.types.Scene.dlr_game_world = bpy.props.EnumProperty(
        name='In the Game', options={'ENUM_FLAG'}, update=_world_changed,
        items=[(gid, label, desc) for gid, label, desc, *_ in WORLD_GROUPS if gid != URN],
        default={g[0] for g in WORLD_GROUPS} - WORLD_DEFAULT_OFF - {URN},
        description='What of the map\'s life is in the game. Sent again on every connect. Patrons, Walkers, Guardians '
                    'the Mid-boss and the labels only come back with Reload Map once removed')
    bpy.types.Scene.dlr_game_urn = bpy.props.BoolProperty(
        name='Soul Urn', default=True, update=_world_changed,
        description='The urn that walks through the map until someone carries it off. Off removes it, and again '
                    'each time the match spawns one. Replays keep theirs')
    bpy.types.Scene.dlr_game_ziplines = bpy.props.BoolProperty(
        name='Ziplines', default=True, update=_world_changed,
        description='The zipline cables in the game. Off hides them from the game\'s picture only: troopers and '
                    'heroes still ride them')
    for name, description in LAYER_DESCRIPTIONS.items():
        setattr(bpy.types.ViewLayer, f'dlr_game_layer_{name.lower()}', bpy.props.BoolProperty(
            name=name, description=description, update=_layers_changed))
    bpy.types.ViewLayer.dlr_game_layer_each_character = bpy.props.BoolProperty(
        name='Each Character', update=_layers_changed,
        description='One more Characters pass per Deadlock rig in the render ("Character <rig>"), drawn with only '
                    'that rig and what is parented to it, held out like the Characters layer. Three more game '
                    'frames per rig (F12 only)')
    bpy.types.ViewLayer.dlr_game_viewport_layer = bpy.props.EnumProperty(
        name='Viewport Layer', default='ALL',
        items=[('ALL', 'All', 'The whole game frame')]
        + [(name, name, LIVE_LAYER_DESCRIPTIONS[name]) for name in LAYER_CLASSES],
        description='The game draws only this render layer in a Rendered viewport. F12 renders the whole frame '
                    'and its ticked layers either way')
    bpy.types.Object.dlr_game_light = bpy.props.BoolProperty(
        name='Light in Game',
        description='The game draws this spot, point or area light too (Deadlock Game render engine)')
    bpy.types.Object.dlr_game_volume = bpy.props.BoolProperty(
        name='Volume in Game', update=lambda obj, _context: obj.update_tag(),
        description='The game draws this smoke domain or VDB volume, lit by the scene\'s lights, in front of and '
                    'behind its own scene. Bake smoke first')
    bpy.types.Object.dlr_game_volume_density = bpy.props.FloatProperty(
        name='Density', min=0.0, soft_max=10.0, default=1.0, update=lambda obj, _context: obj.update_tag(),
        description='Multiplies the material\'s Principled Volume density for the game')
    bpy.types.Object.dlr_game_volume_resolution = bpy.props.IntProperty(
        name='Resolution', min=16, max=256, default=128, update=lambda obj, _context: obj.update_tag(),
        description='Voxels along the longest side sent to the game. Higher is sharper and slower to update')
    bpy.types.Object.dlr_game_volume_ambient = bpy.props.FloatVectorProperty(
        name='Ambient', subtype='COLOR', size=3, min=0.0, soft_max=1.0, default=(0.02, 0.02, 0.02),
        update=lambda obj, _context: obj.update_tag(),
        description='Light reaching the volume from everywhere, on top of the scene\'s lights (the game\'s '
                    'bounce light isn\'t in it)')
    bpy.types.Object.dlr_game_light_fog = bpy.props.FloatProperty(
        name='Light Fog', min=0.0, soft_max=8.0, default=0.0, update=lambda obj, _context: obj.update_tag(),
        description='How strongly this light lights the game\'s volumetric fog, for visible beams (0: not at all). '
                    'Shows only where the map has fog')
    bpy.types.Object.dlr_game_mesh = bpy.props.BoolProperty(
        name='Mesh in Game', default=True, update=_mesh_toggled,
        description='The game draws this object\'s mesh too, with its materials\' base colour or image (Deadlock '
                    'Game render engine). On for every mesh; untick to keep one out. No collision; edits are sent '
                    'once the mesh has been still for a moment')
    bpy.types.Object.dlr_game_npr = bpy.props.BoolProperty(
        name='Hero Shading', update=_npr_toggled,
        description='The game lights this mesh like a hero (toon light, rim light, dark outline) instead of like a '
                    'map prop. Alt+click to set it on every selected mesh')
    bpy.types.Object.dlr_game_rig_meshes = bpy.props.BoolProperty(
        name='Rig Meshes in Game', default=True, update=_rig_meshes_toggled,
        description='The game draws this rig\'s own meshes, with its face rig (shape keys, face bones, mouth) and '
                    'the hero\'s game materials, instead of the hero model. Off: the hero model, posed by the body '
                    'bones only (the face stays at rest)')
    for panel in _shared_panels():
        panel.COMPAT_ENGINES.add(ENGINE_ID)
    bpy.types.VIEW3D_MT_view.append(_view_menu)


def unregister():
    gamerender.disconnect()  # before the settings it reads are gone
    for timer in (_game_state_poll, _refresh_game_state):
        if bpy.app.timers.is_registered(timer):
            bpy.app.timers.unregister(timer)
    bpy.types.VIEW3D_MT_view.remove(_view_menu)
    for panel in _shared_panels():
        panel.COMPAT_ENGINES.discard(ENGINE_ID)
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
    del bpy.types.Scene.dlr_game_world
    del bpy.types.Scene.dlr_game_urn
    del bpy.types.Scene.dlr_game_ziplines
    del bpy.types.Scene.dlr_game_render_size
    del bpy.types.Scene.dlr_game_colour
    for name in LAYER_DESCRIPTIONS:
        delattr(bpy.types.ViewLayer, f'dlr_game_layer_{name.lower()}')
    del bpy.types.ViewLayer.dlr_game_viewport_layer
    del bpy.types.ViewLayer.dlr_game_layer_each_character
    for key in ('rigs', 'models', 'lights'):
        delattr(bpy.types.WindowManager, f'dlr_game_list_{key}')
    del bpy.types.Object.dlr_game_light_fog
    del bpy.types.Object.dlr_game_volume_ambient
    del bpy.types.Object.dlr_game_volume_resolution
    del bpy.types.Object.dlr_game_volume_density
    del bpy.types.Object.dlr_game_volume
    del bpy.types.Object.dlr_game_light
    del bpy.types.Object.dlr_game_mesh
    del bpy.types.Object.dlr_game_rig_meshes
    del bpy.types.Object.dlr_game_npr
