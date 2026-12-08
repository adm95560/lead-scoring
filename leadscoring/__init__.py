"""Lead scoring générique : entraîner et scorer sur n'importe quelle base de prospects."""
__version__ = "2.0.0"

from .config import DatasetConfig, load_config  # noqa: E402,F401
from .scoring import LeadScorer, ModelBundle  # noqa: E402,F401
