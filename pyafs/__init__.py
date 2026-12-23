try:
    from importlib.metadata import PackageNotFoundError, version
except ImportError:
    from importlib_metadata import PackageNotFoundError, version

try:
    __version__ = version("pyafs-astro")
except PackageNotFoundError:
    __version__ = "unknown"

from pyafs.afs import afs
from pyafs.config import AFSConfig
from pyafs.result import AFSComparison, AFSDiagnostics, AFSResult

__all__ = ["AFSComparison", "AFSConfig", "AFSDiagnostics", "AFSResult", "afs"]
