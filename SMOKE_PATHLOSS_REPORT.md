# Physical Path-Loss Smoke Run

Run date: 2026-09-16  
Status: **PASS — 16/16 configured policies completed; 0 failed runs**

## Command

```bash
.venv/bin/python scripts/run_experiment.py \
  --smoke \
  --device cpu \
  --workers 1 \
  --out-dir results_smoke_pathloss_20260916 \
  --set \
    topology.radio_model=log_distance \
    topology.path_loss_exponent=3.0 \
    topology.shadowing_std_db=4.0
```

Runtime environment: CPU, four Torch threads, PyTorch 2.14.0.  
Run budget: 400 training steps, seed 0, one validation episode and two test episodes per model.  
Wall-clock runtime: 1.4 minutes.

## Physical-channel evidence

The saved `resolved_config.yaml` confirms:

- `radio_model: log_distance`
- carrier frequency: 2.4 GHz
- path-loss exponent: 3.0
- shadowing standard deviation: 4.0 dB
- minimum SNR: 0 dB
- minimum end-to-end path success: 0.60

For the proposed GAT+GRU+DSAC+NodeRanking policy on the smoke test episodes:

| Metric | Value |
|---|---:|
| Mean selected-link path loss | 100.1545 dB |
| Mean selected-link SNR | 13.8352 dB |
| Radio candidate outage rate | 0.0327 |
| Accepted end-to-end packet loss | 0.0579 |
| Wireless SLA violation rate | 0.00446 |

## Smoke outcomes

| Policy | Test reward | Acceptance | Mobility stability | End-to-end loss |
|---|---:|---:|---:|---:|
| NodeRanking+Admission | 0.5969 | 0.5648 | 0.9062 | 0.0895 |
| Proposed GAT+GRU+DSAC+NR | 0.5457 | 0.5242 | 0.9596 | 0.0579 |
| NodeRanking | 0.5099 | 0.6905 | 0.9089 | 0.0728 |
| Hybrid GAT+PPO+NodeRankingPrior | 0.5099 | 0.6964 | 0.9179 | 0.0622 |
| MobilityAware(rule) | 0.4895 | 0.6951 | 0.9840 | 0.0761 |

The proposed policy also produced test rewards of 0.3043 on the held-out 40-node set and 0.5716 on the held-out 90-node set.

## Interpretation boundary

This run verifies that the physical path-loss channel, all policy implementations, training loops, validation/test evaluation, transfer probes and result writers execute end to end. It is intentionally too small for a research ranking: one seed, two test episodes and 400 training steps cannot establish superiority. Use the full multi-seed path-loss sweep before making comparative claims.

