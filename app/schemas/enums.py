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


class TurtleStatus(StrEnum):
    SIGHTING = "sighting"
    NESTING = "nesting"
    FALSE_CRAWL = "false_crawl"
    STRANDED = "stranded"
    DECEASED = "deceased"
    OTHER = "other"


class BodyCondition(StrEnum):
    HEALTHY = "healthy"
    SCARRED = "scarred"
    INJURED = "injured"


class HealthStatus(StrEnum):
    UNKNOWN = "unknown"
    HEALTHY = "healthy"
    SCARRED = "scarred"
    INJURED = "injured"


class BodyRegion(StrEnum):
    HEAD = "head"
    CARAPACE = "carapace"
    FRONT_FLIPPER_LEFT = "front_flipper_left"
    FRONT_FLIPPER_RIGHT = "front_flipper_right"
    REAR_FLIPPER_LEFT = "rear_flipper_left"
    REAR_FLIPPER_RIGHT = "rear_flipper_right"
    TAIL = "tail"


class MarkingKind(StrEnum):
    SCRATCH = "scratch"
    WOUND = "wound"
    MISSING_LIMB = "missing_limb"
    DEFORMITY = "deformity"
    BARNACLES = "barnacles"
    FIBROPAPILLOMA = "fibropapilloma"
    TAG_SCAR = "tag_scar"
    OTHER = "other"


class Severity(StrEnum):
    MINOR = "minor"
    MODERATE = "moderate"
    SEVERE = "severe"


class MatchState(StrEnum):
    LIKELY_MATCH = "likely_match"
    REVIEW = "review"
    NO_RELIABLE_MATCH = "no_reliable_match"


class IdentificationMethod(StrEnum):
    PHOTO_MATCH = "photo_match"
    MANUAL = "manual"
    FLIPPER_TAG = "flipper_tag"
    NEW_INDIVIDUAL = "new_individual"
