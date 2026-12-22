"""What the Deadlock render engine's modules share: units, axes and entity numbering of the game."""
import math
import time

from mathutils import Matrix

UNIT = 0.0254
GAME_FROM_BLENDER = Matrix.Diagonal((1 / UNIT, 1 / UNIT, 1 / UNIT, 1)) @ Matrix.Rotation(math.pi / 2, 4, 'Z')
BLENDER_FROM_GAME = GAME_FROM_BLENDER.inverted()
CLIENT_ONLY = 0x4000  # entity indices from here on are the client's own (no server has them)


class LateSpawn:
    """A spawn that timed out: a prop (what = model, extra = entities of it before) or a light (what = targetname,
    extra = its (classname, keys))."""

    def __init__(self, kind, what, extra, name=None):
        self.kind, self.what, self.extra, self.name = kind, what, extra, name
        self.entity = None  # a prop the server has made but the client hasn't got (yet)
        self.origin = None  # where it was last sent to, meanwhile
        self.distance = None  # metres from the game camera, while it waits for the camera to come near
        self.until = time.time() + 60.0
        self.next_check = 0.0
