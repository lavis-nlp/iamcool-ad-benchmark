# Notice: model architectures are not included

This package ships the data loading, training loop, and evaluation code
only. The external model architectures it benchmarks — AnomalyTransformer,
FEDformer, S4, CATCH, GinAR, TimesNet, Autoformer, TimesFM, TimeRCD,
TimeRadar, DADA — belong to other repositories and are **not redistributed
here**. Every one of them is a placeholder in
`src/iamcool_ad_benchmark/models/stubs.py` that raises
`NotImplementedError` until you add the real implementation.

See `src/iamcool_ad_benchmark/models/README.md` for the exact interface each
model must implement, source links, and integration steps.

The only architecture actually included is `ExampleAutoencoder` — a small,
originally-written model used purely to make the pipeline runnable
end-to-end (train/test/evaluate) before any real architecture is added.
