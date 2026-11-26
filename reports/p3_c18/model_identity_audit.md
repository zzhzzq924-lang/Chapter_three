# P3-C18 Model Identity Audit

- Mature MB Actor/Gate assets remain historical reference assets and were not mixed with the P3-C16 Actor.
- P3-C16 seed-0 Actor SHA-256: `b9b907e600e57cfb717d2d39142bf0a9b76b15954905e767c44e288568f70df5`.
- P3-C18 exported proposal Actor is a strict state-dict copy of that Actor; SHA-256 is recorded in `results/p3_c18_mature_composite_restoration/model_registry.json`.
- P3-C18 Gate refuses a mismatched proposal Actor hash at load time.
- Formal test assets were not accessed.

