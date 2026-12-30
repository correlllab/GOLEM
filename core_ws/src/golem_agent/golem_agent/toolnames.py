"""Name the tools of tools.Toolbox: those that move nothing or stop, and the motions."""

READ_TOOLS = ('get_state', 'look', 'point_at', 'wait_goal', 'cancel', 'recall', 'get_object_pose',
              'get_robocasa_task', 'list_topics', 'topic_info', 'topic_hz', 'topic_echo',
              'give_feedback')
MOTION_TOOLS = ('step', 'go_to', 'navigate', 'explore', 'locate', 'grasp', 'place',
                'move_hand', 'set_hand', 'tuck_arms', 'apply_wrench')
TOOLS = READ_TOOLS + MOTION_TOOLS
