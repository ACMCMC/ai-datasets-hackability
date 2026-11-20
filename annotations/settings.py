"""Paths and constants shared by every step of the annotation study."""
import os

from hackability.data import CFG


HERE   = os.path.dirname(os.path.abspath(__file__))
EXPORT = f"{CFG['work_dir']}/detectorscope/export"
SEED   = 0
LABELS = {"artifact": "Artifact", "not_artifact": "Not an artifact"}
