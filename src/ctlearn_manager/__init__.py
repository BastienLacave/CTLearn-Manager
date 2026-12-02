from importlib.metadata import PackageNotFoundError, version

from .model_manager import *
from .tri_model import *
from .tri_model_collection import *
from .project import *

try:
    __version__ = version("ctlearn-manager")
except PackageNotFoundError:
    __version__ = "0.0.0"
