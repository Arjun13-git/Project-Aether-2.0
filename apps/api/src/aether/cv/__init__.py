"""VHR computer-vision evidence layer (ADR-025; contracts ``docs/cv/CV-*.md``).

Stage C: a deterministic, model-free core. Synthetic sources and a scripted fake detector only. This package
has no ML, GPU or network dependency and does not establish real-world object-detection accuracy. It is
additive. Phase 1/2 measurement and ``analyst.v2`` never import it, and it is gated by
``AETHER_CV_DETECTION_ENABLED`` (off by default) at its persistence boundary.
"""
