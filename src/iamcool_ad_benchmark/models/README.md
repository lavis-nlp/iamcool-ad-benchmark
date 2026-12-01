# Model architectures are NOT included

This package ships the data loading, training loop, and evaluation only.
None of the external architectures' code is redistributed here — each is a
placeholder in `stubs.py` that raises `NotImplementedError` until you drop
in the real implementation yourself.

## Interface your model must implement

Two families, matching how each architecture is already structured in the
internal pipeline this package was extracted from — so integrating the real
code is a straight copy, not a rewrite.

### 1. Reconstruction models

```python
class Model(nn.Module):
    def __init__(self, configs):
        ...  # configs.enc_in, configs.seq_len, configs.d_model, ...

    def forward(self, x_enc):
        # x_enc: [B, L, C] float tensor
        return reconstruction  # same shape as x_enc
```

Applies to: `AnomalyTransformer`, `FEDformer`, `S4`, `CATCH`, `GinAR`,
`TimesNet`, `Autoformer`.

**Hyperparameters:** `run.py` exposes each architecture's own hyperparameters
as CLI flags (`--dropout`, `--d_ff`, plus S4/CATCH/GinAR/TimesNet/Autoformer-
specific ones) and
reaches your model as plain `configs` attributes, no extra wiring needed.
Per-model values in `scripts/train_<Model>.sh` come from a sweep already run
in the original pipeline (see each script's header comment).

**Note on `AnomalyTransformer`:** `run.py`'s training step always uses
plain MSE, but AnomalyTransformer's paper trains with a minimax
association-discrepancy loss -- integrating it for real will likely also
need a model-specific change to `run.py`'s loss/training step.

### 2. Zero-shot / frozen scoring models

```python
class Model:
    def __init__(self, configs):
        ...  # load frozen pretrained weights

    def score_batch(self, x_enc):
        return anomaly_score  # [B, L] float tensor/array, no training needed
```

Applies to: `TimesFM`, `TimeRCD`, `TimeRadar`, `DADA`. `run.py` never calls
`.train()` on these — only `test_<name>.sh` scripts exist for them.

## How to integrate one

1. Replace the matching stub class in `stubs.py` (or add a new module next
   to it) with the real model, copied from its source repo.
2. Register it in `models/__init__.py`'s `MODEL_REGISTRY` (and `ZERO_SHOT_MODELS`
   if it's a scoring model).
3. **Cite the architecture's own paper** in your write-up and in a header
   comment of the file you add — see the paper citations in the top-level
   `README.md`'s **References** section; repos to integrate from below.

## Source repositories (for integration)

| Model              | Repository                                               |
|---------------------|-----------------------------------------------------------|
| AnomalyTransformer | https://github.com/thuml/Anomaly-Transformer              |
| FEDformer          | https://github.com/MAZiqing/FEDformer (original); adapted here via https://github.com/thuml/Time-Series-Library |
| S4                 | https://github.com/state-spaces/s4                        |
| CATCH              | https://github.com/decisionintelligence/CATCH             |
| GinAR              | https://github.com/GestaltCogTeam/GinAR                   |
| TimesNet           | https://github.com/thuml/TimesNet (also in thuml/Time-Series-Library) |
| Autoformer         | https://github.com/thuml/Autoformer (also in thuml/Time-Series-Library) |
| TimesFM            | https://github.com/google-research/timesfm — this package targets TimesFM 3: weights https://huggingface.co/google/timesfm-3.0-pytorch |
| TimeRCD            | https://github.com/thu-sail-lab/Time-RCD                  |
| TimeRadar          | https://github.com/mala-lab/TimeRadar (no accessible public checkpoint/license found at time of writing — verify before use) |
| DADA               | https://github.com/decisionintelligence/DADA               |

`ExampleAutoencoder` is the only architecture actually included; it is
original code written for this package, not a reproduction of any paper.
