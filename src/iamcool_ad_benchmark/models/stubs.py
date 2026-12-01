"""Placeholders for external model architectures.

NONE of these contain the real architecture -- their code belongs to other
repositories and is not redistributed here. Each stub exists only to (a)
document the exact interface the real model must implement, and (b) let
`run.py`/the scripts fail with a clear, actionable error instead of an
import error. See models/README.md for integration instructions and the
license/citation note for each one.

Two interface families (both already how this repo's own internal
`add_models/` structures these exact architectures -- see that repo's
`add_models/<Name>/`):
  - reconstruction models: `forward(x_enc) -> reconstruction` (same shape as
    `x_enc`), trained with a reconstruction loss.
  - zero-shot / frozen scoring models: `score_batch(x_enc) -> anomaly_score`,
    no training step at all.
"""


class _ReconstructionStub:
    repo_url = None

    def __init__(self, configs):
        self.configs = configs

    def _not_integrated(self):
        raise NotImplementedError(
            f"{type(self).__name__} is not integrated. This package only ships the "
            f"interface stub -- drop in the real architecture from {self.repo_url} "
            f"as described in models/README.md."
        )

    def forward(self, x_enc):
        self._not_integrated()

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def parameters(self):
        # Raise immediately rather than returning an empty iterator: building
        # an optimizer on top of that would fail with a confusing "empty
        # parameter list" error instead of this stub's actual, actionable one.
        self._not_integrated()

    def to(self, *_args, **_kwargs):
        return self

    def train(self, *_args, **_kwargs):
        return self

    def eval(self, *_args, **_kwargs):
        return self


class _ZeroShotStub:
    repo_url = None

    def __init__(self, configs):
        self.configs = configs

    def score_batch(self, x_enc):
        raise NotImplementedError(
            f"{type(self).__name__} is not integrated. This package only ships the "
            f"interface stub -- drop in the real, frozen model from {self.repo_url} "
            f"as described in models/README.md. No training step is needed for it "
            f"(zero-shot)."
        )

    def to(self, *_args, **_kwargs):
        return self

    def eval(self, *_args, **_kwargs):
        return self


# -- Reconstruction-style architectures --------------------------------------

class AnomalyTransformerStub(_ReconstructionStub):
    repo_url = "https://github.com/thuml/Anomaly-Transformer"


class FEDformerStub(_ReconstructionStub):
    repo_url = "https://github.com/thuml/Time-Series-Library"


class S4Stub(_ReconstructionStub):
    repo_url = "https://github.com/state-spaces/s4"


class CATCHStub(_ReconstructionStub):
    repo_url = "https://github.com/decisionintelligence/CATCH"


class GinARStub(_ReconstructionStub):
    repo_url = "https://github.com/GestaltCogTeam/GinAR"


class TimesNetStub(_ReconstructionStub):
    repo_url = "https://github.com/thuml/TimesNet"


class AutoformerStub(_ReconstructionStub):
    repo_url = "https://github.com/thuml/Autoformer"


# -- Zero-shot / frozen scoring architectures --------------------------------

class TimesFMStub(_ZeroShotStub):
    repo_url = "https://github.com/google-research/timesfm"


class TimeRCDStub(_ZeroShotStub):
    repo_url = "https://github.com/thu-sail-lab/Time-RCD"


class TimeRadarStub(_ZeroShotStub):
    # No accessible public checkpoint/license for this repo at the time of
    # writing (it 404s on the Hugging Face Hub) -- integrate from whatever
    # source you obtain the weights/code from, and verify the license first.
    repo_url = "https://github.com/mala-lab/TimeRadar"


class DADAStub(_ZeroShotStub):
    repo_url = "https://github.com/decisionintelligence/DADA"
