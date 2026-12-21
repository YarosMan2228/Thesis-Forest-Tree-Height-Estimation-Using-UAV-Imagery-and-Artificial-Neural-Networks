"""treeheight: individual tree height estimation from overlapping UAV / aerial RGB frames.

Pipeline (thesis chapters 4.6-4.7):
  Stage 1  tree localisation (DeepForest or NEON crown CSV)        -> treeheight.localization
  Stage 2  joint optical-flow + disparity network (shared encoder)  -> treeheight.models
  Stage 3  metric height  h = z1 - z0  from the disparity map       -> treeheight.geometry
"""

__version__ = "0.1.0"
