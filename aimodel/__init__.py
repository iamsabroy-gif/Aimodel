"""The old name of Opachi, kept so that copies installed before the rename keep working.

They restart themselves after an update with `python -m aimodel.server`, and people may have scripts that
`import aimodel`. Every `aimodel.<module>` is found in the opachi folder, so it runs the current code. Copies
updated from a ZIP still have their old aimodel/*.py files lying here; those are never used.
"""

import os as _os

import opachi as _opachi

__path__ = [_os.path.dirname(_opachi.__file__)]
LearningModel = _opachi.LearningModel
__all__ = ["LearningModel"]
