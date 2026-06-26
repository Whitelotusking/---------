# baseline_kangaroo

Canonical Kangaroo baseline results. Use this folder as the primary baseline source.

- Settings: num_envs=128, num_steps=128, mp_workers=16.
- Seed0 and seed1 include the 20M checkpoint copied from repeat_baseline.
- Seed2 should be launched with the same settings and BLENDRL_OUT_PATH=baseline_kangaroo/out.
- Plots under plots/numenvs_128 are truncated to global_step <= 20,000,000.
