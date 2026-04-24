# Legacy Scripts (Frozen)

These files reproduce the original preprint experiments. They are NOT part
of the public `nagme` library API. Do not depend on them from new code.

- `nag_mapelites_qd.py` — architecture specs, cells, operations (incl. P1.1
  AdaptiveChannelLayer fix).
- `nag_mapelites_qd_part2.py` — evaluator, mutator, MAP-Elites loop.
- `nag_mapelites_qd_main.py` — pipeline orchestration + baselines.
- `NAG_MEQD_Complete_SelfContained.ipynb` — single-file Colab notebook.

The modern library lives in `nagme/`. Legacy integration is wrapped by
`nagme/integrations/nagme_native.py`.
