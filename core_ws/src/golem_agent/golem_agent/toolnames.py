"""Name the tools of tools.Toolbox: those that move nothing or stop, and the motions."""

READ_TOOLS = ('get_state', 'look', 'wait_goal', 'cancel', 'recall', 'get_object_pose',
              'get_robocasa_task', 'give_feedback')
MOTION_TOOLS = ('step', 'go_to', 'navigate', 'explore', 'locate', 'grasp', 'place',
                'move_hand', 'set_hand')
TOOLS = READ_TOOLS + MOTION_TOOLS
