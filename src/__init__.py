"""entity_resolution_arena: a planted-identity arena for record linkage.

The honest pipeline lives in :mod:`src.resolve` (normalize -> block -> score -> cluster) and is
scored against planted truth by :mod:`src.evaluation`. See CLAUDE.md for the full map.
"""

__version__ = "0.1.0"
