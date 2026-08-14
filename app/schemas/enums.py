from enum import StrEnum


class TurtleSpecies(StrEnum):
    HAWKSBILL = "hawksbill"
    GREEN = "green"
    LOGGERHEAD = "loggerhead"
    LEATHERBACK = "leatherback"
    OLIVE_RIDLEY = "olive_ridley"
    UNKNOWN = "unknown"


class TurtleSex(StrEnum):
    MALE = "male"
    FEMALE = "female"
    UNKNOWN = "unknown"


class TurtleSide(StrEnum):
    LEFT = "left"
    RIGHT = "right"
