# Software Requirements Specification

## Mobility-Aware IoT/Edge Service Placement Benchmark (MAGARL)

| | |
|---|---|
| **Document** | Software Requirements Specification |
| **System** | `magarl_paper` — mobility-aware service placement benchmark and model comparison |
| **Version** | 1.1 — physical path-loss extension |
| **Status** | Physical channel implemented; full retraining and final calibration pending |
| **Verification** | Six radio tests and the six-episode revised validation gate pass; full retraining remains pending |

> **How to read this.** Requirements are numbered and phrased as single testable
> statements. §3–§9 specify behaviour; §10 is the complete configuration surface;
> §11 records known limitations honestly, including things that are deliberately
> unmodelled. Where the implementation and an earlier design intent disagreed, the
> implementation was corrected or the requirement was rewritten to match reality —
> §12 lists every such reconciliation.

---

## 1. Purpose and scope

**1.1 Purpose.** This system evaluates service-placement policies for an IoT/edge
network in which the infrastructure itself moves, fails, recovers at reduced
capacity, and idles unused capacity to save energy. It exists to answer one
question defensibly: *does a mobility-aware, graph-based reinforcement learning
policy outperform rule-based allocators and published prior methods, and by how
much, with what statistical confidence?*

**1.2 Scope.** The system covers episode generation, simulation, policy training,
evaluation and statistical comparison. It does **not** cover deployment to real
hardware, real-time operation, or any network function beyond service placement
and migration.

**1.3 Intended readers.** Researchers extending the benchmark; reviewers assessing
the experimental design; co-authors writing the methodology section.

**1.4 Definitions.**

| Term | Meaning |
|---|---|
| **Episode** | One complete 200-step scenario, generated once and replayed identically by every policy |
| **Source** | The node that issues a request. Fixed for the task's lifetime; cannot be relocated |
| **Host** | The node chosen to execute the service |
| **LET** | Link Expiration Time — seconds until two nodes drift out of radio range |
| **Path loss** | Large-scale attenuation between transmitter and receiver, expressed in dB |
| **SNR** | Received signal-to-noise ratio after path loss, antenna gain and receiver noise |
| **Handoff** | Re-placement of a task whose host failed or became unreachable |
| **SON** | Self-Organizing Network — here, the automatic sleep/wake controller |
| **Feasibility mask** | The set of nodes legally selectable for the current request |

---

## 2. System overview

A single centralised controller observes a graph of 60 nodes and, at each of 200
steps, places at most one arriving service request on one node or refuses it.

```
  build_dataset  ──▶  check_dataset  ──▶  smoke  ──▶  run_experiment
  (generate           (HARD GATE:          (wiring    (16 models × N seeds,
   episodes)           4 checks)            only)      paired + Holm-corrected)
```

**2.1** The system **shall** be a single-agent Markov decision process. One policy
makes one decision per step. It is not multi-agent.

**2.2** The system **shall** generate every episode once, persist it, and replay it
identically for every policy, so that a score difference is attributable to the
policy and not to one policy having drawn an easier world.

**2.3** The system **shall** operate on a flat pool of nodes in which every node is
simultaneously a potential source and a potential host. There are no device/server
tiers.

---

## 3. Network, nodes and services

### 3.1 Network

| ID | Requirement |
|---|---|
| **NET-01** | The network **shall** consist of `data.node_sizes` nodes (default 60) positioned in a square of side `network.area_size_m` (1000 m). |
| **NET-02** | A fraction `network.mobile_fraction` (0.90) of nodes **shall** be mobile; the remainder are fixed infrastructure. |
| **NET-03** | Each node **shall** carry CPU capacity, storage capacity, processing delay, energy and reliability, drawn per episode from `env.capacity_range`, `env.proc_delay_range` and `env.reliability_range`. |
| **NET-04** | A fraction `env.initial_load` (0.80) of each node's capacity **shall** be permanently committed as background load. Free capacity is capped at `capacity × (1 − initial_load)`, and a task releasing resources **shall** return them to that ceiling, never to the physical capacity. |

### 3.2 Node placement families

| ID | Requirement |
|---|---|
| **NET-05** | Each episode **shall** use one of four placement families — `uniform`, `clustered`, `grid`, `corridor` — assigned round-robin by episode index. |
| **NET-06** | Placement, not an edge generator, **shall** be the source of structural variety, because links are formed from position so that movement drives topology. |

### 3.3 Service requests

| ID | Requirement |
|---|---|
| **SVC-01** | Each request **shall** specify CPU, storage, bandwidth, delay budget, connectivity requirement, priority, duration and a source node. |
| **SVC-02** | Requests **shall** be drawn from three traffic classes — low 40%, medium 35%, high 25% — with the ranges in §10. |
| **SVC-03** | A fraction `service.mobile_source_prob` (0.70) of requests **shall** originate at a mobile node. |
| **SVC-04** | The source node **shall** be fixed for the life of the task and **shall not** be relocated by any policy, including across migrations. |

---

## 4. Mobility

| ID | Requirement |
|---|---|
| **MOB-01** | Each mobile node **shall** be assigned one of five movement patterns — `random_walk`, `random_waypoint`, `gauss_markov`, `reference_point_group`, `manhattan` — sampled from the `mobility.patterns` mixture. |
| **MOB-02** | Node speeds **shall** be drawn uniformly from `[network.min_speed_mps, network.max_speed_mps]` = [1, 20] m/s. |
| **MOB-03** | The simulation time step **shall** be `mobility.time_step_s` = 1.0 s. |
| **MOB-04** | Nodes reaching an area boundary **shall** reflect off it rather than being clamped, so that nodes do not accumulate along edges and distort the topology. |
| **MOB-05** | Mobility state — positions, mobile flags, patterns, speeds, headings — **shall** be taken from the episode record at reset, so movement is identical across policies for a given episode. |
| **MOB-06** | Gauss-Markov mean speed and heading **shall** be refreshed after the episode override, so the process reverts toward the episode's values and not toward re-sampled ones. |

**Measured behaviour** (test split): realised pattern mix within 1% of configuration;
mean displacement ≈ 10 m/step.

---

## 5. Topology and routing

| ID | Requirement |
|---|---|
| **TOP-01** | Endpoint-type ranges — static–static 260 m, mobile–static 225 m, mobile–mobile 185 m — **shall** act as maximum radio-range caps. |
| **TOP-02** | Under `link_model: disk` a link **shall** require physical availability. Under `waxman` a distance-decay probability **shall** additionally apply, using a per-pair draw frozen for the episode so that links break because nodes moved, not because the draw was repeated. |
| **TOP-03** | Each node **shall** retain at most `topology.max_neighbors` (10) nearest neighbours, symmetrised. *(Note: symmetrisation re-admits edges a node did not itself select, so this is a per-node selection budget, not a hard degree cap — see LIM-06.)* |
| **TOP-04** | The topology **shall** rebuild every `topology.rebuild_interval` (2) steps, and immediately on any failure or recovery. |
| **TOP-05** | In `radio_model: log_distance`, path loss **shall** be `PL(d)=PL(d0)+10n log10(d/d0)+Xσ`, where `PL(d0)` is the free-space reference loss and `Xσ` is lognormal shadowing in dB. |
| **TOP-06** | One shadowing value **shall** be drawn per unordered node pair, mirrored between directions, frozen for the episode and reproduced from the episode seed. |
| **TOP-07** | Received power and receiver noise **shall** determine SNR. SNR **shall** determine physical availability, normalized Shannon capacity and expected Rayleigh block-outage probability. |
| **TOP-08** | Each edge **shall** expose the existing four attributes `[capacity, expected latency, packet loss, normalised LET]`; raw path loss shall generate these attributes rather than silently changing the policy input dimension. |
| **TOP-09** | Expected link latency **shall** include propagation, payload transmission and the expected retry factor `1/(1−packet_loss)`, so reliability affects routing without policy-dependent random packet drops. |
| **TOP-10** | LET **shall** be the positive root of \|dr + dv·t\| = R using the same safe availability radius as link formation. |
| **TOP-11** | Routing **shall** be a widest-shortest path: Dijkstra over expected latency, restricted to links meeting the request's bandwidth, returning latency, hop count, path LET and multiplicative path success. |
| **TOP-12** | A path's LET **shall** be the minimum LET of its constituent links, and path success **shall** be the product of constituent-link success probabilities. |

**Pre-extension measured behaviour**: median link life 7.7–8.6 s against a mean task holding time
of ~13 steps — the typical link expires before the typical task completes, which is
the tension the reward is built around. These values shall be recomputed under the
physical channel before publication.

---

## 6. Failure and recovery

| ID | Requirement |
|---|---|
| **FAIL-01** | Each live node **shall** fail with probability `failure.node_failure_prob` (0.02) per step. |
| **FAIL-02** | A fraction `failure.regional_prob` (0.45) of failures **shall** be *regional*, additionally failing every live node within `failure.regional_radius_m` (200 m) of the seed. |
| **FAIL-03** | Which failures are regional **shall** be decided at episode-build time and recorded, while the neighbourhood expansion **shall** be applied at run time because it depends on live positions. |
| **FAIL-04** | Failed nodes **shall not** exceed `failure.max_failed_fraction` (0.25) of the network. |
| **FAIL-05** | Each failed node **shall** recover with probability `failure.node_recovery_prob` (0.15) per step. |
| **FAIL-06** | Recovery **shall** restore a node to a uniformly drawn 45–90% of its capacity *immediately before the outage*, so repeated cycles compound. |
| **FAIL-07** | A recovered node **shall** carry a recovery marker for `failure.recovery_memory_steps` (6) steps. |
| **FAIL-08** | The complete failure and recovery schedule **shall** be pre-rolled into the episode record and replayed identically by every policy. |

**Measured behaviour**: ~216 seed failures per episode, 45% regional, ~209 recoveries,
24.1% of nodes down on average against the 25% cap.

---

## 7. Task lifecycle and migration

| ID | Requirement |
|---|---|
| **TSK-01** | An accepted request **shall** hold its CPU and storage on the host for `duration` steps, then release them. |
| **TSK-02** | A task **shall** be evicted when its host fails, or when the host becomes unreachable from the task's source. |
| **TSK-03** | An evicted task **shall** release its resources exactly once, **shall** be marked as not hosted, and **shall not** subsequently be counted as completed or hold its former host awake. |
| **TSK-04** | Evicted tasks **shall** re-enter as handoff requests and **shall** be served before new arrivals. |
| **TSK-05** | A task whose lifetime expires while awaiting re-placement **shall** be recorded as `expired_in_queue`, not as completed. |
| **TSK-06** | Because a handoff consumes the step that would otherwise serve a new arrival, the mix of new-arrival and migration decisions **shall** be allowed to differ by policy, while the total number of decisions per episode remains identical. |

**Measured behaviour**: 69% of evictions are mobility-driven, 31% failure-driven.

---

## 8. Demand, energy and the control plane

### 8.1 Diurnal demand

| ID | Requirement |
|---|---|
| **DEM-01** | One episode **shall** span 24 simulated hours, opening at `diurnal.start_hour` (06:00) so the night block is contiguous. |
| **DEM-02** | Whether a request arrives at a step **shall** be drawn against the hour-of-day intensity in `diurnal.profile`; a step with no arrival carries no decision and no reward. |
| **DEM-03** | Demand **shall** be varied by arrival probability, not by request size, so a quiet hour leaves genuinely spare capacity. |
| **DEM-04** | The arrival schedule **shall** be pre-rolled into the episode record. |

**Measured behaviour**: ~118 arrivals per 200 steps; intensity 0.08 at 02:00 rising to 0.98 at 14:00.

### 8.2 SON energy saving

| ID | Requirement |
|---|---|
| **SON-01** | Nodes idle for `sleep.idle_steps_before_sleep` (3) steps **shall** become eligible for sleep. |
| **SON-02** | A sleeping node **shall** be excluded from the feasibility mask and **shall** require `sleep.wake_steps` (2) steps to become available. |
| **SON-03** | A node currently hosting a task **shall never** be slept. |
| **SON-04** | The awake reserve **shall** be demand-driven: an EWMA of *observed* arrivals plus a blocking term, above hard floors `sleep.min_awake` (12) and `sleep.reserve_fraction` (0.15) of live nodes. |
| **SON-05** | The controller **shall not** read the demand profile — it must react to observed load, not foreknowledge. |
| **SON-06** | Energy **shall** be accounted against an all-awake baseline so that saving is measurable. |

**Measured behaviour**: 57.2% asleep at night vs 18.2% by day; 22.8% energy saved at 1.19% blocking.

### 8.3 Control plane

| ID | Requirement |
|---|---|
| **CTL-01** | A single centralised controller **shall** observe the whole graph and make one decision per step. |
| **CTL-02** | The controller's network view **shall** lag reality by `observation.delay_steps` steps (default 0); the service vector **shall** always be current. |
| **CTL-03** | Under `observation.delay_mask: false` (default) feasibility **shall** be enforced against true state, modelling a host that knows its own condition while the controller reasons on a stale global picture. |
| **CTL-04** | The primary orchestrator **shall** fail with probability `orchestrator.failure_prob` per step and restart after `orchestrator.recovery_steps`. |
| **CTL-05** | While the primary is down, a standby **shall** take over, running a fixed rule (`orchestrator.backup_policy`) on a view lagging by `orchestrator.backup_delay_steps`. |
| **CTL-06** | Steps on which the standby acted **shall not** be used as training samples by any agent, because the applied action was not the agent's. |
| **CTL-07** | Orchestrator outages **shall** be pre-rolled into the episode record. |

---

## 9. Interfaces, models and evaluation

### 9.1 Observation and action

| ID | Requirement |
|---|---|
| **OBS-01** | The observation **shall** contain `node_features [N,13]`, `edge_index [2,E]`, `edge_attr [E,4]`, `service_features [15]`, `action_mask [N+1]`, `heuristic_prior [N+1]`. |
| **OBS-02** | Node features **shall** be, in order: cpu, storage, proc_delay, energy, reliability, x, y, speed, is_mobile, recovery_age, degree, path_LET, awake. |
| **OBS-03** | Service features **shall** be, in order: cpu, storage, bw, delay_req, conn_req, priority, duration, is_handoff, src_x, src_y, src_mobile, remaining, outage, hour_sin, hour_cos. |
| **OBS-04** | Rule-based policies **shall** read only the observation dictionary, with no privileged access to environment internals. |
| **ACT-01** | The action space **shall** be `N+1`: one action per node plus an explicit reject, always available. |
| **ACT-02** | A node **shall** be feasible only if alive, awake, energy above `env.min_energy`, reachable at the required bandwidth, meeting `proc_delay + path_latency ≤ delay_req`, `degree/max_neighbors ≥ conn_req`, and, in physical radio mode, `path_success ≥ topology.min_path_success`. |
| **ACT-03** | Under `env.capacity_in_mask: false` (default) capacity **shall not** gate feasibility; over-subscription **shall** instead be charged through `reward.overload`, making refusal a real decision. |

### 9.2 Reward

| ID | Requirement |
|---|---|
| **RWD-01** | Reward **shall** be a weighted sum clipped to ±`reward.clip` (5.0). |
| **RWD-02** | On acceptance the reward **shall** include: accept (1.00), priority bonus (0.30), mobility stability (1.00), restore speed (1.00), handoff success (0.80), SON redundancy (0.60), topology adaptation (0.50), recovery reuse (0.30), degraded resilience (0.25), less delay (0.45), continuity (0.40), energy (0.20), outage backlog (0.15), end-to-end packet loss (0.75) and over-subscription (8.00). |
| **RWD-03** | `mobility_stability` **shall** be `clip(path_LET / holding_time, 0, 1)` — a placement is paid for surviving its task's lifetime. |
| **RWD-04** | Rejection **shall** cost `reward.false_reject` (0.60) when a feasible host existed and `reward.correct_reject` (0.05) when none did; a rejected handoff **shall** cost `handoff_drop × (0.35 + 0.65·priority)`. |
| **RWD-05** | An energy term **shall** pay `reward.energy_saving` on the network sleep ratio and charge `reward.sleep_blocking` when an arrival fails and only a sleeping node could have served it. |
| **RWD-06** | An SLA term **shall** charge `reward.sla_violation` on the fraction of live tasks whose path has drifted outside its delay budget or below the minimum path-success threshold. |

### 9.3 Models

| ID | Requirement |
|---|---|
| **MDL-01** | The comparison set **shall** contain 16 models: 8 rule-based, 2 published prior methods, 6 on the shared learned backbone. |
| **MDL-02** | The shared backbone **shall** be: graph encoder (MLP/GCN/GraphSAGE/GAT) → optional GRU over a 5-step embedding history → masked actor head. |
| **MDL-03** | The only difference between `GAT+GRU+PPO` and `GAT+GRU+DSAC` **shall** be the learning rule. |
| **MDL-04** | The heuristic prior **shall** enter as an additive logit bias before masking, weighted by `model.prior_weight`. |
| **MDL-05** | `AlwaysMigrate` and `NeverMigrate` **shall** share one placement rule and differ only in whether a handoff is re-placed, so they bracket the migration decision. |
| **MDL-06** | Published baselines (`RL-IoT`, `Intell-Per-IoT`) **shall** train on revenue-to-cost — the objective their source paper states — routed by `ModelSpec.reward_mode`. All other learned models train on the shaped reward. |
| **MDL-07** | Every model **shall** be evaluated on identical metrics regardless of training objective. |
| **MDL-08** | At least one rule-based baseline (`NodeRanking+Admission`) **shall** be capable of refusing work, so that admission control is not a capability only learned models possess. |

### 9.4 Evaluation and validation

| ID | Requirement |
|---|---|
| **EVA-01** | Splits **shall** be disjoint: 200 train / 40 validation / 60 test episodes. |
| **EVA-02** | Models **shall** train on `train` and be reported on `test`. |
| **EVA-03** | Evaluation **shall** iterate episodes in fixed order so every model is scored on exactly the same episodes. |
| **EVA-04** | Acceptance **shall** be normalised over arrivals, not steps, so the diurnal trough is not reported as a policy property. |
| **EVA-05** | Trained policies **shall** additionally be scored on held-out node counts (`data.transfer_node_sizes` = 40, 90) without retraining. |
| **EVA-06** | Results **shall** be broken out per placement family. |
| **EVA-07** | A `timeseries_bins`-point cumulative trajectory **shall** be reported per model per seed. |
| **EVA-08** | Comparisons against the proposed model **shall** be paired by seed and Holm-corrected for multiple comparisons. |
| **EVA-09** | Physical-channel experiments **shall** report mean link path loss, mean link SNR, radio outage rate, accepted end-to-end packet loss and wireless-SLA violation. |
| **EVA-10** | Path-loss sensitivity **shall** sweep at least three exponents and three shadowing deviations on identical episode seeds; radio parameters shall be calibrated against connectivity and feasibility before model rankings are inspected. |
| **VAL-01** | The pipeline **shall** stop if the validation gate fails. |
| **VAL-02** | The gate **shall** require ≥ 4 feasible hosts per decision. |
| **VAL-03** | The gate **shall** require a rule-based allocator to beat Random by ≥ 10%. |
| **VAL-04** | The gate **shall** fail if any reward term sits at its ceiling for ≥ 90% of candidates. |
| **VAL-05** | The gate **shall** fail if any reported signal is pinned at a bound for all but at most one policy, unless listed in `validation.known_pinned`. |
| **VAL-06** | The gate's signal reductions **shall** match those of the results table exactly, or it tests a different quantity from the one reported. |
| **VAL-07** | The gate's policy set **shall** include an admission-capable policy, so a metric pinned only because no policy can express the decision is distinguishable from one pinned structurally. |

---

## 10. Configuration surface

Defaults as shipped. Sections in file order.

**Top level** — `seed` 42 · `device` auto

**data** — `dir` datasets · `train_episodes` 200 · `val_episodes` 40 · `test_episodes` 60 ·
`families`/`placements` [uniform, clustered, grid, corridor] · `node_sizes` [60] ·
`transfer_node_sizes` [40, 90]

**network** — `area_size_m` 1000 · `mobile_fraction` 0.90 · `min_speed_mps` 1.0 · `max_speed_mps` 20.0

**mobility** — `patterns` {static 0.00, random_walk 0.25, random_waypoint 0.30, gauss_markov 0.20,
reference_point_group 0.15, manhattan 0.10} · `time_step_s` 1.0 · `gauss_markov_alpha` 0.75 ·
`pause_steps` [0,3] · `group_count` 3 · `group_radius_m` 120 · `manhattan_block_m` 125

**topology** — `link_model` disk · `waxman_alpha` 0.4 · `waxman_beta` 0.1 ·
`radio_model` log_distance · `carrier_frequency_hz` 2.4e9 · `tx_power_dbm` 20 ·
`combined_antenna_gain_db` 0 · `reference_distance_m` 1 · `path_loss_exponent` 3.0 ·
`shadowing_std_db` 4 · `channel_bandwidth_hz` 20e6 · `noise_figure_db` 7 ·
`min_snr_db` 0 · `capacity_reference_bps` 100e6 · `phy_efficiency` 1 ·
`outage_spectral_efficiency` 1 · `payload_bits` 1e6 · `max_packet_loss` 0.95 ·
`min_path_success` 0.60 ·
`static_static_range_m` 260 · `mobile_static_range_m` 225 · `mobile_mobile_range_m` 185 ·
`max_neighbors` 10 · `rebuild_interval` 2 · `link_margin_m` 10 · `bandwidth_base` 1.0 ·
`bandwidth_slope` 0.50 · `latency_base` 0.010 · `latency_slope` 0.140 · `packet_loss_slope` 0.25 ·
`cluster_count` 4 · `cluster_spread_m` 110 · `cluster_stray_frac` 0.15 · `grid_jitter_m` 45 ·
`corridor_width_m` 130

**observation** — `delay_steps` 0 · `delay_mask` false

**orchestrator** — `enabled` false · `failure_prob` 0.010 · `recovery_steps` 5 · `backup` true ·
`backup_delay_steps` 3 · `backup_policy` NodeRanking

**diurnal** — `enabled` true · `start_hour` 6.0 · `night_start` 22.0 · `night_end` 5.0 ·
`profile` 24 hourly intensities (0.10 min at 02:00–03:00, 1.00 peak at 09:00 and 15:00)

**sleep** — `enabled` true · `idle_steps_before_sleep` 3 · `wake_steps` 2 · `min_awake` 12 ·
`reserve_fraction` 0.15 · `awake_headroom` 0.90 · `demand_alpha` 0.92 · `block_boost` 2.50 ·
`sleep_power` 0.02 · `idle_power` 0.10

**failure** — `node_failure_prob` 0.02 · `regional_prob` 0.45 · `regional_radius_m` 200 ·
`node_recovery_prob` 0.15 · `max_failed_fraction` 0.25 · `recovery_restore` [0.45, 0.90] ·
`recovery_memory_steps` 6

**service** — `traffic_mix` {low 0.40, medium 0.35, high 0.25} ·
low {cpu [0.04,0.16], storage [0.04,0.16], bw [0.04,0.18], delay [0.30,0.90], duration [3,10]} ·
medium {cpu [0.10,0.32], storage [0.10,0.34], bw [0.10,0.36], delay [0.18,0.70], duration [5,18]} ·
high {cpu [0.18,0.55], storage [0.18,0.58], bw [0.22,0.62], delay [0.08,0.45], duration [8,30]} ·
`priority` [0.2,1.0] · `connectivity_req` [0.0,0.5] · `mobile_source_prob` 0.70

**reward** — `accept` 1.00 · `priority_bonus` 0.30 · `delay` 0.45 · `energy` 0.20 ·
`mobility_stability` 1.00 · `degraded_resilience` 0.25 · `recovery_reuse` 0.30 ·
`handoff_success` 0.80 · `handoff_drop` 1.20 · `restore_speed` 1.00 · `restore_tau` 3.0 ·
`son_redundancy` 0.60 · `son_backup_target` 8 · `topology_adapt` 0.50 · `continuity` 0.40 ·
`continuity_cap` 3 · `outage_backlog` 0.15 · `energy_saving` 0.45 · `sleep_blocking` 0.70 ·
`invalid_action` 1.00 · `false_reject` 0.60 · `correct_reject` 0.05 · `overload` 8.00 ·
`packet_loss` 0.75 · `sla_violation` 0.40 · `clip` 5.0

**env** — `max_steps` 200 · `capacity_in_mask` false · `initial_load` 0.80 · `min_energy` 0.10 ·
`proc_delay_range` [0.02,0.30] · `reliability_range` [0.75,1.0] · `capacity_range` [0.45,1.0] ·
`energy_per_cpu` 0.10 · `energy_base` 0.05

**model** — `hidden_dim` 128 · `gat_heads` 4 · `gat_layers` 2 · `dropout` 0.10 ·
`temporal_layers` 1 · `temporal_history_len` 5 · `prior_weight` 1.0

**ppo** — `lr` 3e-4 · `gamma` 0.99 · `gae_lambda` 0.95 · `clip_range` 0.20 · `epochs` 4 ·
`rollout_steps` 512 · `minibatch_size` 128 · `entropy_coef` 0.01 · `value_coef` 0.50 ·
`max_grad_norm` 0.5 · `target_kl` 0.03

**dsac** — `lr` 3e-4 · `gamma` 0.99 · `tau` 0.005 · `batch_size` 48 · `replay_size` 8000 ·
`min_replay_size` 500 · `updates_per_step` 1 · `update_every` 1 · `alpha` 0.20 ·
`automatic_entropy_tuning` true · `target_entropy_scale` 0.60 · `grad_clip_norm` 5.0

**pg** *(published-baseline family)* — `lr` 0.005 · `update_every` 100 · `hidden_dim` 64 ·
`baseline_momentum` 0.90 · `grad_clip_norm` 5.0 · `type_low` 0.15 · `type_high` 0.30

**efficiency** — `alpha_cpu` 1.0 · `beta_storage` 1.0 · `gamma_bandwidth` 1.0

**validation** — `known_pinned` [invalid_action]

**experiment** — `train_steps` 10000 · `val_episodes` 10 · `test_episodes` 30 ·
`seeds` [42,43,44,45,46] · `out_dir` results · `torch_threads` 4 · `timeseries_bins` 10

---

## 11. Known limitations

Stated explicitly so they can be disclosed rather than discovered in review.

| ID | Limitation |
|---|---|
| **LIM-01** | **Validation is never used for selection.** Models train for a fixed budget and the final agent is evaluated on both validation and test. There is no checkpointing or early stopping, so the validation split is effectively a second test set. |
| **LIM-02** | **`invalid_action` cannot vary** in the default configuration, because every model is masked. It is acknowledged in `validation.known_pinned`. It *does* become live under `observation.delay_mask: true`. |
| **LIM-03** | **Roughly a third of placements host the service on its own source node**, which receives maximum mobility stability free from the `INF_LET` sentinel — there is no path, so nothing can expire. The heaviest reward term therefore does not test mobility for those decisions. |
| **LIM-04** | **Grid episodes average 3.69 feasible hosts**, below the gate's own ≥ 4 threshold, while the pooled average passes. One quarter of the benchmark sits in a regime the gate would reject if tested separately. |
| **LIM-05** | **Capacity erodes ~74% over an episode** through multiplicative partial recovery. This is deliberate, but it is a strong effect and it coincides with the diurnal night trough late in the episode. |
| **LIM-06** | **`max_neighbors` is a per-node selection budget, not a hard degree cap** — symmetrisation re-admits edges a node did not itself select, so realised degree can exceed it. |
| **LIM-07** | **Waxman link probability is effectively `2p − p²`**, not `p`, because the frozen per-pair draw is `min(U, Uᵀ)`. Only affects `link_model: waxman`; the default is `disk`. |
| **LIM-08** | **The controller is assumed to have perfect global state** at `delay_steps: 0`. On a topology whose median link survives ~8 s this is a strong assumption; `observation.delay_steps` exists to relax it. |
| **LIM-09** | **Orchestrator failure is modelled but disabled by default**, and its outage schedule is fixed at dataset build time — enabling it for an experiment requires rebuilding the dataset. |
| **LIM-10** | **`data.val_episodes`/`test_episodes` (40/60 generated) and `experiment.val_episodes`/`test_episodes` (10/30 scored) share leaf names.** Only the first 10 and 30 are ever evaluated. |
| **LIM-11** | **Regional failure victims have no scheduled recovery** — the builder tracks only seed nodes. In practice most nodes become seeds eventually, so impact is small but it is unmodelled. |
| **LIM-12** | **Closed in build v3 (19 Nov 2026, L60).** Earlier builds did not persist trained policies: `save`/`load` existed on the three agent families but were never called, so a reported number could not be reproduced from a checkpoint, only by re-running with the same seed. From v3, `experiment.save_checkpoints: true` (default) saves each trained policy before its first evaluation and `scripts/replay_checkpoints.py` re-scores it without retraining; see `MAGARL_OwnConfig_Documentation_20261119/` (CK-1 to CK-13). Runs made before v3, including the 15-seed run (seeds 42–56), saved nothing and cannot be replayed. |
| **LIM-13** | **The configuration loader performs no schema validation.** A mistyped `--set` key silently creates an unused section and the run proceeds with the old value. |
| **LIM-14** | **The full-budget experiment (10 000 steps × 5 seeds) has not been executed.** All results to date are at reduced budget and are indicative only. |
| **LIM-15** | **The radio model is a noise-limited large-scale abstraction.** It omits mapped buildings, antenna heights, scheduling interference and sampled fast fading; the Rayleigh outage formula represents an expectation rather than packet-level simulation. |
| **LIM-16** | **Bandwidth is peak per-link capacity, not shared airtime.** Simultaneous services do not contend for a scheduler, so the physical link budget must not be interpreted as a complete MAC-layer model. |
| **LIM-17** | **All archived result CSVs predate physical path loss.** Tensor shapes remain compatible because edge features stay four-dimensional, but every learned model must be retrained before any new-channel comparison is reported. |

---

## 12. Reconciliation record

Defects found by a source audit and corrected so that implementation matches this specification.

| Area | Finding | Resolution |
|---|---|---|
| Task lifecycle | Evicted tasks stayed in `self.tasks`, were released a second time on expiry, counted as completed, and held their former host awake | Evicted tasks marked not-hosted; released once; expiry while queued recorded as `expired_in_queue` (**TSK-03**, **TSK-05**) |
| PPO | `act()` latched `eval()` and never restored — rollouts collected without dropout, updates with it | Training mode saved and restored |
| Validation gate | `reported()` reduced acceptance, delay, path latency and handoff success differently from the results table | Reductions aligned; comment added requiring them to stay in step (**VAL-06**) |
| Configuration | `capacity_in_mask` and `delay_mask` code fallbacks were `True` while the YAML shipped `false` | Fallbacks aligned to shipped values |
| Episode builder | Unguarded division by zero in mobility pattern weights | Explicit error with the offending configuration |
| Registry | Declared 15 models, returned 16; `NodeRanking+Admission` had no stated role | Corrected to 16 with a documented role (**MDL-08**) |
| Documentation | Observation dimensions, heuristic column map, `ModelSpec.family` vocabulary, reward-routing comment and `overload` comment all described superseded behaviour | Corrected against the code |
| Control plane | `orchestrator.enabled` is read at build time as well as run time | Documented in config and **LIM-09** |
| Radio model | Packet loss was a distance proxy and did not affect link availability, routing, reward or reported reliability | Added a shadowed log-distance link budget, SNR-derived capacity/loss, expected-retry routing, path-success feasibility, reward and metrics (**TOP-05–TOP-12**, **EVA-09–EVA-10**) |

**Verification status.** The original reconciliation passed its dataset gate and
16-model smoke. The path-loss extension passes six unit tests and the revised
six-episode validation gate. Its full 10,000-step, five-seed retraining remains
required before any performance claim.
