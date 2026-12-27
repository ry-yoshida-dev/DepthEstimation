"""
No GLPN checkpoint is declared, because the license of its weights is contradictory.

The model card of ``vinvino02/glpn-nyu`` declares ``license: apache-2.0``, while the original repository
(https://github.com/vinvino02/GLPDepth) permits non-commercial use only. The checkpoint loads by its repository id, with
the license the settings declare.
"""

from model_downloader import ModelCatalog

GLPN_WEIGHTS: ModelCatalog = ModelCatalog(())
