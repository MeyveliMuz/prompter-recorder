# Minimal stub: resemble-enhance imports deepspeed only for training; inference never calls it.
class DeepSpeedConfig:
    def __init__(self, *a, **k): pass
def init_distributed(*a, **k): pass
