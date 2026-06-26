# PPO Score Notes for Qbert

## Modern ALE/Qbert-v5 Reference

CleanRL/OpenRLBenchmark reports the following Atari PPO result for Qbert-v5:

- `cleanrl/ppo_atari.py`: `17246.27 +/- 605.40`
- `openai/baselines PPO2-CNN`: `15228.25 +/- 920.95`

Source: https://docs.cleanrl.dev/rl-algorithms/ppo/

This is the most directly useful engineering baseline for the modern
`ALE/Qbert-v5` environment.

## Original PPO Paper Reference

The original PPO paper reports Qbert in Appendix B, Table 6:

- `Qbert`: `10065.7 / 15316.6 / 14293.3` for `A2C / ACER / PPO`

Source: https://arxiv.org/abs/1707.06347

Important: this table is for the OpenAI Gym Atari games available at the time
of the 2017 paper. It is not an `ALE/Qbert-v5` result, so it should not be used
as a strict one-to-one comparison against modern Gymnasium/ALE-v5 runs.
