"""Scene categories used by the pretrained classifier."""

SCENE_LABELS = (
    "animal",
    "architecture",
    "cityscape",
    "human",
    "indoor",
    "landscape",
    "night",
    "other",
    "plant",
    "static",
)

NUM_SCENE_CLASSES = len(SCENE_LABELS)

SCENE_TO_INDEX = {label: index for index, label in enumerate(SCENE_LABELS)}
