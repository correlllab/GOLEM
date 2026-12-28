"""Name the tools of tools.Toolbox: those that only read or stop, and those that move the robot."""

READ_TOOLS = ('get_state', 'look', 'wait_goal', 'cancel', 'recall')
MOTION_TOOLS = ('step', 'go_to', 'navigate', 'explore', 'locate', 'grasp', 'place', 'pick_place',
                'move_hand', 'set_hand')
TOOLS = READ_TOOLS + MOTION_TOOLS
