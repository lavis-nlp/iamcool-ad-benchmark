"""Model registry.

`ZERO_SHOT_MODELS` names use `score_batch(x_enc)` and skip training
entirely; every other name uses `forward(x_enc)` and goes through the
normal reconstruction training loop. See models/README.md before adding a
real architecture.
"""

from .example_autoencoder import Model as ExampleAutoencoder
from .stubs import (
    AnomalyTransformerStub,
    AutoformerStub,
    CATCHStub,
    DADAStub,
    FEDformerStub,
    GinARStub,
    S4Stub,
    TimeRadarStub,
    TimeRCDStub,
    TimesFMStub,
    TimesNetStub,
)

ZERO_SHOT_MODELS = {"TimesFM", "TimeRCD", "TimeRadar", "DADA"}

MODEL_REGISTRY = {
    "ExampleAutoencoder": ExampleAutoencoder,
    "AnomalyTransformer": AnomalyTransformerStub,
    "FEDformer": FEDformerStub,
    "S4": S4Stub,
    "CATCH": CATCHStub,
    "GinAR": GinARStub,
    "TimesNet": TimesNetStub,
    "Autoformer": AutoformerStub,
    "TimesFM": TimesFMStub,
    "TimeRCD": TimeRCDStub,
    "TimeRadar": TimeRadarStub,
    "DADA": DADAStub,
}


def build_model(name, configs):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](configs)


def is_zero_shot(name):
    return name in ZERO_SHOT_MODELS
