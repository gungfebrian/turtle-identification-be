import os

# Keep pytest fast: do not load torch models unless a test opts in.
os.environ.setdefault("ML_MODELS_ENABLED", "false")
