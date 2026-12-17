"""
SemanticKITTI-compatible 6-Camera 3D Panoptic Segmentation Ontology & Color Palettes.

Follows exact SemanticKITTI binary .label format:
    uint32 panoptic_label = (uint32(instance_id) << 16) | (uint32(semantic_id) & 0xFFFF)
where:
    instance_id == 0  -> Stuff class (floor/road, wall/building, ceiling, desk/structure, unlabeled)
    instance_id >= 1  -> Unique global 3D Thing instance across all 6 cameras!
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Set, Tuple
import colorsys
import numpy as np


# Semantic ID -> (name, is_thing, RGB [0..255], dbscan_eps_m, min_3d_pts, max_extent_m)
SEMANTIC_CLASSES: Dict[int, dict] = {
    # --- STUFF (instance_id = 0) ---
    0:  {"name": "unlabeled",     "thing": False, "rgb": (58,  64,  74)},
    40: {"name": "road_ground",   "thing": False, "rgb": (128, 64, 128)},  # Official SemanticKITTI road magenta-purple
    48: {"name": "sidewalk_curb", "thing": False, "rgb": (195, 170, 145)}, # Architectural sidewalk / desk surface
    50: {"name": "building_wall", "thing": False, "rgb": (118, 146, 178)}, # Building / fence / wall steel-blue
    52: {"name": "structure_top", "thing": False, "rgb": (74,  96,  86)},  # Upper structure / tree canopy / ceiling

    # --- THINGS (instance_id >= 1, both outdoor traffic & indoor lab supported) ---
    10: {"name": "car",           "thing": True, "rgb": (0,   160, 255), "eps": 0.55, "min_pts": 18, "max_ext": 6.8},
    11: {"name": "bicycle",       "thing": True, "rgb": (100, 230, 245), "eps": 0.30, "min_pts": 10, "max_ext": 2.5},
    15: {"name": "motorcycle",    "thing": True, "rgb": (30,  110, 255), "eps": 0.35, "min_pts": 12, "max_ext": 2.8},
    18: {"name": "truck",         "thing": True, "rgb": (140,  70, 255), "eps": 0.65, "min_pts": 25, "max_ext": 12.0},
    20: {"name": "bus",           "thing": True, "rgb": (200,  60, 230), "eps": 0.65, "min_pts": 25, "max_ext": 14.0},
    30: {"name": "person",        "thing": True, "rgb": (255,  55,  65), "eps": 0.25, "min_pts": 12, "max_ext": 2.3},
    60: {"name": "chair",         "thing": True, "rgb": (255, 168,  20), "eps": 0.18, "min_pts": 20, "max_ext": 1.6},
    61: {"name": "monitor_tv",    "thing": True, "rgb": (0,   218, 240), "eps": 0.16, "min_pts": 20, "max_ext": 1.8},
    62: {"name": "laptop",        "thing": True, "rgb": (55,  125, 255), "eps": 0.12, "min_pts": 12, "max_ext": 0.9},
    63: {"name": "keyboard",      "thing": True, "rgb": (250, 232,  45), "eps": 0.10, "min_pts": 10, "max_ext": 0.8},
    64: {"name": "potted_plant",  "thing": True, "rgb": (40,  220,  95), "eps": 0.18, "min_pts": 15, "max_ext": 1.5},
    65: {"name": "table_sofa",    "thing": True, "rgb": (185,  90, 255), "eps": 0.25, "min_pts": 30, "max_ext": 3.0},
    66: {"name": "equipment_obj", "thing": True, "rgb": (255,  75, 195), "eps": 0.15, "min_pts": 12, "max_ext": 1.6},
    81: {"name": "traffic_sign",  "thing": True, "rgb": (255, 230,  40), "eps": 0.30, "min_pts": 10, "max_ext": 2.5},
}

# COCO class ID (YOLOv8 / YOLO11) -> Our SemanticKITTI-6Cam semantic ID
COCO_TO_SEMANTIC_ID: Dict[int, int] = {
    0:  30,  # person
    1:  11,  # bicycle
    2:  10,  # car
    3:  15,  # motorcycle
    5:  20,  # bus
    7:  18,  # truck
    9:  81,  # traffic light
    11: 81,  # stop sign
    24: 66,  # backpack
    26: 66,  # handbag
    28: 66,  # suitcase
    39: 66,  # bottle
    41: 66,  # cup
    56: 60,  # chair
    57: 65,  # couch
    58: 64,  # potted plant
    60: 65,  # dining table
    62: 61,  # tv / monitor
    63: 62,  # laptop
    66: 63,  # keyboard
    72: 66,  # refrigerator / cabinet appliance
    73: 66,  # book
    75: 64,  # vase
}

# Priority order when multiple 2D masks overlap on the same pixel (smaller/foreground objects win)
CLASS_PRIORITY: Dict[int, int] = {
    30: 100,  # person
    62: 95,   # laptop
    63: 92,   # keyboard
    61: 90,   # monitor_tv
    64: 85,   # potted_plant
    60: 80,   # chair
    10: 95,   # car
    11: 94,   # bicycle
    15: 94,   # motorcycle
    18: 93,   # truck
    20: 93,   # bus
    81: 88,   # traffic_sign
    66: 75,   # equipment_obj
    65: 60,   # table_sofa (lowest priority among things so chairs/laptops/people on top win)
}

# High-contrast golden-angle perceptual palette for distinct 3D instances
_CURATED_INSTANCE_RGB: List[Tuple[int, int, int]] = [
    (255,  62,  77),  # 1 vivid crimson
    (0,   228, 255),  # 2 electric cyan
    (255, 184,   0),  # 3 bright amber
    (66,  235, 108),  # 4 neon green
    (175,  82, 255),  # 5 vivid violet
    (255,  94, 196),  # 6 hot magenta
    (56,  148, 255),  # 7 sky cobalt
    (255, 240,  50),  # 8 lemon yellow
    (255, 118,  45),  # 9 tangerine
    (0,   245, 180),  # 10 mint aqua
    (220,  65, 255),  # 11 orchid purple
    (135, 245,  45),  # 12 lime chartreuse
    (255,  90, 128),  # 13 coral rose
    (75,  195, 255),  # 14 glacier blue
    (255, 208,  92),  # 15 warm gold
    (118, 125, 255),  # 16 periwinkle
    (255, 130, 165),  # 17 flamingo pink
    (45,  212, 160),  # 18 emerald teal
    (245, 160,  75),  # 19 apricot
    (168, 215, 255),  # 20 ice blue
]


def get_instance_rgb(instance_id: int) -> Tuple[int, int, int]:
    """Return a deterministic, high-contrast RGB color (0..255) for global instance_id >= 1."""
    if instance_id <= 0:
        return (58, 64, 74)
    if instance_id <= len(_CURATED_INSTANCE_RGB):
        return _CURATED_INSTANCE_RGB[instance_id - 1]
    # Golden ratio hue stepping for unlimited instances
    h = ((instance_id * 0.618033988749895) % 1.0)
    s = 0.78 + 0.18 * ((instance_id % 3) / 2.0)
    v = 0.92 + 0.08 * (((instance_id + 1) % 2))
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (int(r * 255), int(g * 255), int(b * 255))


def encode_panoptic_labels(semantic_ids: np.ndarray, instance_ids: np.ndarray) -> np.ndarray:
    """Encode into official SemanticKITTI uint32 binary format."""
    sem = semantic_ids.astype(np.uint32) & np.uint32(0xFFFF)
    inst = instance_ids.astype(np.uint32) & np.uint32(0xFFFF)
    return (inst << np.uint32(16)) | sem


def decode_panoptic_labels(labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Decode official SemanticKITTI uint32 binary format into (semantic_ids, instance_ids)."""
    sem = (labels & np.uint32(0xFFFF)).astype(np.int32)
    inst = (labels >> np.uint32(16)).astype(np.int32)
    return sem, inst


def write_semantickitti_yaml(out_path: Path) -> None:
    """Write a standard SemanticKITTI-compatible YAML config file."""
    lines = [
        "# SemanticKITTI-6Cam Panoptic Segmentation Configuration",
        "# Label binary format: uint32 = (instance_id << 16) | (semantic_id & 0xFFFF)",
        "labels:",
    ]
    for cid in sorted(SEMANTIC_CLASSES.keys()):
        lines.append(f"  {cid}: \"{SEMANTIC_CLASSES[cid]['name']}\"")

    lines.append("color_map: # BGR as in official SemanticKITTI")
    for cid in sorted(SEMANTIC_CLASSES.keys()):
        r, g, b = SEMANTIC_CLASSES[cid]["rgb"]
        lines.append(f"  {cid}: [{b}, {g}, {r}]")

    lines.append("thing_ids:")
    for cid in sorted(SEMANTIC_CLASSES.keys()):
        if SEMANTIC_CLASSES[cid]["thing"]:
            lines.append(f"  - {cid}")

    lines.append("stuff_ids:")
    for cid in sorted(SEMANTIC_CLASSES.keys()):
        if not SEMANTIC_CLASSES[cid]["thing"]:
            lines.append(f"  - {cid}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
