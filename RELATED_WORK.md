# Related Work: Failure and Recovery Models in Edge Service Placement

This section positions the present work against prior art specifically on **how node failure is
modelled and how recovery is performed**. Placement and migration under mobility are surveyed
extensively elsewhere; what follows concentrates on the failure/recovery axis, because that is where
the surveyed literature diverges most sharply from one another and from the framework this work
extends.

Every entry below was verified against publisher metadata (Crossref, or the publisher's own record)
for title, venue, volume and pages. Where a paper's failure model is motivational rather than
formal, that is stated.

---

## 1. Comparison of failure and recovery treatment

| Work | Venue, year | Failure model | Recovery model | Mobility | Sleep / energy |
|---|---|---|---|---|---|
| Siew et al., *FIRE* | IEEE TSC, 2025 | Per-timeslot probability, Markovian, treated as a **rare event** (ε ≈ 0.01); failure indicator in the state; action-independent | **Proactive backup provisioning** — backup replicas placed and migrated as an explicit action; failed server returns after a fixed downtime | User mobility across access points (Markov transitions) | — |
| Babaiyan et al. | Scientific Reports, 2026 | Two coupled sources: server execution failure (exponential) and mobility-induced link failure | **Recovery scheme is itself a learned action** — retry, recovery block, or re-offload | SUMO/TraCI vehicle traces | — |
| Zhang et al. | Sensors 24(21):6984, 2024 | Per-node probabilistic task-failure rate, static per node class | **Active replication** (task duplicated to several nodes) plus rescheduling | None — fixed 2 cloud / 4 edge / 20 device topology | — |
| Rahman & Boutaba, *SVNE* | IEEE TNSM 10(2):105–118, 2013 | Single **substrate link** failure; Poisson arrivals, MTTR per link | Proactive survivable multi-commodity flow (primary + backup bandwidth) and reactive rerouting; link-level only, no backup nodes | None (static wired substrate) | — |
| Shahriar et al. | IEEE TNSM 14(2):261–274, 2017 | Single **substrate node** failure affecting a *batch* of virtual networks simultaneously | Purely **reactive re-embedding**, no pre-reserved backup (deliberately, to avoid idle capacity) | None | — |
| Guo et al. | J. Lightwave Technol. 32(3):483–493, 2014 | Single **facility node** failure | **Backup nodes**, both failure-dependent and failure-independent protection | None (optical substrate) | — |
| Zhao et al. | Applied Sciences 12(19):9987, 2022 | Edge servers error-prone with **time-varying failure rates estimated online** from observed outcomes | Resubmission plus redundant path selection | Shanghai Telecom base-station traces | — |
| Cheng et al. | IEEE TNSM 21(1):558–573, 2024 | **Adversarial, non-probabilistic** — binary failure indicators under a cardinality budget (robust optimisation) | **Partial / degraded**: second-stage reallocation after failure realisation, with unmet demand a first-class variable | None (static aggregated demand) | — |
| Lera et al. | IEEE IoT-J 6(2):3641–3651, 2019 | Random **permanent** fog-device failures injected cumulatively, swept 0 → all nodes | **Partial / degraded, never repaired**: reroute over longer surviving paths, then service loss | Explicitly not modelled | — |
| Zhao et al. | IEEE TSC 15(3):1732–1745, 2022 | *Motivational only* — heterogeneity and transient interruption motivate the work; no formal failure process | Proactive redundancy: multiple **active** instances pre-deployed; no repair process | Not modelled (static EUA geolocations) | — |
| Wu et al. (survey) | IEEE COMST 17(2):803–826, 2015 | No outage model of its own, but the one surveyed source that explicitly discusses the **sleep–failure interaction in both directions** | Compensation by neighbours: cell zooming, cooperative relaying, coverage extension | Aggregate handover flow only | **Yes** — sleep-mode techniques are the subject |
| Masoudi et al. | IEEE TVT 72(1):1224–1239, 2023 | **None.** The only adverse event is a self-inflicted QoS violation caused by sleeping too aggressively | No self-healing; recovery is component **reactivation** with a defined activation delay | Not modelled | **Yes** — risk-aware sleep via DQN |
| Kuehn & Mashaly | Ad Hoc Networks 25:497–504, 2015 | **None** — servers are only deliberately deactivated | Activation-on-demand via hysteresis thresholds | N/A (data centre) | **Yes** |
| **Cao et al.** (framework extended here) | IEEE IoT-J, 2025 | **None** | **None** | **None** (static substrate) | — |
| **This work** | — | Per-node/step probability (0.02) with **45% spatially correlated regional outages** (all live nodes within 200 m), capped at 25% of the network, **pre-rolled into the episode record** | **Partial and cumulative** — restore to 45–90% of *current* capacity, so repeated cycles compound; plus a handoff queue that re-places evicted work | 6 patterns, 90% mobile nodes, link-expiration-driven | **Yes** — SON sleep with demand-driven reserve |

---

## 2. Failure-aware reinforcement learning for placement and migration

The closest prior art to this work is **FIRE** (Siew et al., IEEE Transactions on Services Computing,
2025), which is the only surveyed approach that treats failure as a *statistically rare* event
requiring an explicit correction: vanilla reinforcement learning underweights outcomes it seldom
samples, so FIRE applies importance sampling over rare failure states and proves boundedness and
convergence for the tabular case. Backup placement is an explicit action alongside primary
placement, and the reward combines delay, migration, failure and backup-storage cost.

FIRE and the present work occupy **different failure regimes**, and this distinction matters when
interpreting either. FIRE's stated design point is a per-timeslot failure probability of
approximately 0.01, chosen so that failures are rare enough to need a sampling correction. The
environment used here operates in a high-failure regime by construction: roughly 216 seed failure
events per episode hold about 24% of nodes down at any instant, against a 25% cap. Rare-event
correction is therefore unnecessary here, while the questions that dominate — how a heavily degraded
network should be used, and where work should be placed when a quarter of it is unavailable — do not
arise in FIRE's regime. Neither regime subsumes the other.

**Babaiyan et al.** (Scientific Reports, 2026) make the *recovery strategy itself a learned action*,
selecting among retry, recovery-block and re-offload per failed task, over SUMO-driven vehicle
mobility. This is the most sophisticated recovery-action space in the surveyed set, and it is the
closest analogue to the migration decision studied here — although recovery there restores service
without degrading the host, whereas recovery here returns a node at reduced capacity.

**Zhang et al.** (Sensors, 2024) use graph reinforcement learning with active replication: a task is
duplicated across several nodes so that a single failure is masked. The topology is fixed, so
mobility plays no part.

## 3. Survivability in virtual network embedding

Because the framework extended here is a virtual-network-embedding formulation, it is worth
establishing that survivability is a long-standing concern *within that exact problem family* — the
absence of a failure model in the reference framework is a scope choice, not a reflection of the
field.

**SVNE** (Rahman & Boutaba, IEEE TNSM, 2013) protects against single substrate **link** failure,
combining a proactive survivable multi-commodity-flow embedding with reactive rerouting.
**Shahriar et al.** (IEEE TNSM, 2017) address single substrate **node** failure and argue
deliberately *against* pre-reserved backup, on the grounds that idle backup capacity is wasteful;
their recovery is purely reactive re-embedding of the failed virtual nodes and their incident links.
**Guo et al.** (Journal of Lightwave Technology, 2014) take the opposite position, provisioning
explicit backup facility nodes under both failure-dependent and failure-independent protection.

Three points follow for the present work. First, the proactive-versus-reactive trade-off is already
well posed in this literature, and the `AlwaysMigrate` / `NeverMigrate` reference pair used here is
the mobile-placement analogue of it. Second, all three assume a **static substrate**: a failure is an
isolated event against an otherwise fixed graph, so there is no interaction between failure and
topology change. Third, and most relevant, a multi-node embedding is *more* exposed to node failure
than a single-node placement, since a service survives only if every one of its components does — for
a k-component service and per-node failure probability p, survival is (1 − p)^k. A framework that
embeds services across 2–10 substrate nodes and models no failure at all is therefore making a
stronger reliability assumption than a single-placement formulation would.

## 4. Availability- and resilience-aware placement

Two works model recovery as **partial** rather than complete, which is the assumption closest to the
one adopted here.

**Cheng et al.** (IEEE TNSM, 2024) formulate failure adversarially rather than probabilistically:
binary failure indicators over edge nodes constrained by a cardinality budget, solved as a two-stage
robust optimisation. Crucially, **unmet demand is a first-class decision variable** — the model
accepts that some demand will go unserved after a failure, rather than assuming full restoration.
**Lera et al.** (IEEE IoT-J, 2019) inject permanent, never-repaired fog-device failures and sweep
them cumulatively to network collapse, reporting a two-level degradation: first longer paths and
higher delay, then outright service loss.

**Zhao et al.** (IEEE TSC, 2022) place multiple *active* redundant microservice instances across base
stations. Their failure model is motivational rather than formal — heterogeneity and transient
interruption justify redundancy, but no failure process is specified — so the work is best read as
proactive redundancy design rather than as a failure-recovery study.

The recovery model used here differs from all three in being **cumulative**: a node returns at 45–90%
of the capacity it had *before* the outage, so repeated failure/recovery cycles ratchet capacity down
multiplicatively over an episode. Cheng et al. and Lera et al. both model incomplete service, but
neither models progressive degradation of the substrate itself.

## 5. Energy saving, sleep modes, and the reserve question

The energy mechanism used here — idling unused nodes during the diurnal demand trough while holding
a reserve awake — has its own literature, largely disjoint from the failure work above.

**Wu et al.** (IEEE Communications Surveys & Tutorials, 2015) survey base-station sleep-mode
techniques and are the one surveyed source that addresses the **sleep–failure interaction in both
directions**: sleeping equipment reduces the capacity available to absorb an outage, while surviving
active stations compensate for a failed neighbour through cell zooming, cooperative relaying and
coverage extension. That bidirectional coupling is precisely the trade-off the reserve policy here is
designed to manage.

**Masoudi et al.** (IEEE TVT, 2023) manage sleep depth with a DQN under a *risk-aware* objective, and
are explicit that the only adverse event modelled is a **self-inflicted** QoS violation caused by
sleeping too aggressively — there is no hardware failure. Recovery is component reactivation with a
defined activation delay, which is the direct analogue of the wake latency modelled here.
**Kuehn & Mashaly** (Ad Hoc Networks, 2015) activate and deactivate data-centre servers on
load-dependent hysteresis thresholds, again with no failure process.

The distinction to draw is that in all three, sleeping is the *only* reason a resource is
unavailable. Here, sleeping and failure are independent causes of unavailability that interact: an
outage can consume the very reserve the energy policy was holding back, and the controller must
respond to observed blocking without foreknowledge of the demand curve.

## 6. Scope of the framework being extended

Cao et al. (IEEE Internet of Things Journal, 2025) specify substrate and service graphs, four
orchestration modules, and a five-layer policy network, and report acceptance ratio, CPU, storage and
bandwidth utilisation and revenue-to-cost. Across the paper, no node or link failure model appears;
the terms fault, reliability, recovery, resilience, outage, survivability, remapping, backup and
redundancy do not occur in the text, and the two occurrences of "failure" both denote *allocation*
failure — a service that could not be embedded. The Updation module decrements remaining resources
after a successful allocation and has no path for capacity to be lost involuntarily, and the
evaluation loop visits each service once without revisiting placed services.

This is a legitimate scope choice for a resource-allocation study on a static substrate, and is
described here as a difference in scope rather than a defect. It does mean, however, that the
framework offers no mechanism that a failure could invoke: an outage would break every service with a
component on the failed node, and nothing in the orchestration pipeline would detect or repair it.

## 7. What this work adds

Against the surveyed literature, three elements of the failure/recovery model here are not present
in any single prior work.

**Spatially correlated failure.** 45% of failure events are regional, taking down every live node
within a 200 m radius of the seed. The surveyed work models failures as independent per node or per
link (SVNE, Lera et al., Zhang et al.), as a batch sharing one failed substrate node (Shahriar et
al.), or adversarially under a cardinality budget (Cheng et al.). None models *geographic*
correlation, which is the form a physical outage actually takes and which interacts directly with a
mobile topology, since the set of nodes inside the radius changes as nodes move.

**Cumulative partial recovery.** Recovery returns a node to 45–90% of its capacity immediately
before the outage, so degradation compounds across cycles rather than resetting. Cheng et al. and
Lera et al. model incomplete *service*; neither models progressive degradation of the *substrate*.

**Failure, mobility and energy in one model.** FIRE and Babaiyan et al. combine failure with
mobility but not energy; Masoudi et al. and Kuehn & Mashaly address sleep-mode energy with no failure
process; Wu et al. discuss the coupling but as a survey rather than an evaluated model. No surveyed
work evaluates all three together, which is required to expose the interaction reported here: 69% of
task evictions are caused by mobility rather than failure, and the energy controller's reserve is
what determines whether a mobility- or failure-induced eviction can be re-placed at all.

A fourth contribution is methodological rather than modelling. The failure and recovery schedule is
**pre-rolled into the episode record** and replayed identically by every policy under comparison.
When failures are sampled online, two policies diverge into different random streams as soon as their
actions differ, so part of any score difference is attributable to one policy having drawn an easier
sequence of outages. None of the surveyed works states this control. Fixing the schedule makes the
comparison exact at the episode level: every model faces the same outages at the same steps, and a
difference in score is attributable to the policy.
