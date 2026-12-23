"""Environment patch that blocks a broken torchvision import before transformers is loaded."""
import sys
from types import ModuleType
from importlib.machinery import ModuleSpec

_meta_dummy = ModuleType('torchvision._meta_registrations')
_meta_dummy.__spec__ = ModuleSpec('torchvision._meta_registrations', None)
sys.modules['torchvision._meta_registrations'] = _meta_dummy

try:
    import torchvision
except Exception:
    pass

if 'torchvision' in sys.modules:
    tv = sys.modules['torchvision']
    if getattr(tv, '__spec__', None) is None:
        tv.__spec__ = ModuleSpec('torchvision', None)
