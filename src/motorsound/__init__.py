"""motorsound: unsupervised electric-motor fault detection from sound."""

from .alert import AlertMonitor, State
from .config import Config, load_config
from .features import FeatureExtractor
from .model import GaussianModel
from .pipeline import Detector, WindowResult, train_detector

__version__ = "0.1.0"

__all__ = [
    "AlertMonitor",
    "Config",
    "Detector",
    "FeatureExtractor",
    "GaussianModel",
    "State",
    "WindowResult",
    "load_config",
    "train_detector",
    "__version__",
]
