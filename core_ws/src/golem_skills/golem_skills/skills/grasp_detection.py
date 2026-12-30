"""Name the battery-workcell class labels in words SAM knows."""


# Phrases for the battery-workcell class labels (yolo_server's DEFAULT_QUERIES, spelled as
# its labels, 'OrageCover' included), so a label given as goal.target_object is asked about
# in words; any other target is sent as given.
LABEL_PHRASES = {'bolt': 'bolt', 'busbar': 'bus bar', 'interiorscrew': 'interior screw',
                 'nut': 'nut', 'oragecover': 'orange cover', 'screw': 'screw',
                 'screwhole': 'screw hole'}


def perception_name(obj):
    """Return the phrase perception queries use for `obj`: a class label's, else itself."""
    return LABEL_PHRASES.get(obj.strip().lower(), obj)
