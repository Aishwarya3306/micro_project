"""AutoML Feature Selection toolkit."""
from .core import FeatureEngineering
from .evaluation import SelectionComparator

__all__ = ["FeatureEngineering", "SelectionComparator"]
__version__ = "0.2.0"
