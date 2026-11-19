"""Learner parameter hashes after 200 training steps on a small fresh dataset (letter15 set)."""
import hashlib, os, sys, tempfile, random
sys.path.insert(0, os.getcwd())
import numpy as np, torch
torch.set_num_threads(1)
from config import load_config, set_by_path
from data.episodes import build_dataset, load_split
from evaluation.registry import all_specs
from evaluation.runner import make_env, make_agent, training_reward
cfg = load_config()
if "policy_set" in cfg["experiment"]:
    set_by_path(cfg, "experiment.policy_set", "letter15")
for k, v in (("data.train_episodes", 2), ("data.val_episodes", 1), ("data.test_episodes", 2), ("env.max_steps", 100),
             ("model.hidden_dim", 16), ("model.gat_heads", 2), ("model.gat_layers", 1), ("dsac.min_replay_size", 32),
             ("dsac.batch_size", 8), ("ppo.rollout_steps", 64), ("ppo.minibatch_size", 16), ("pg.update_every", 20)):
    set_by_path(cfg, k, v)
d = tempfile.mkdtemp(); build_dataset(cfg, d, seed=23, log=lambda *a, **k: None)
train = load_split(d, "train")
out = []
for name in ("GAT+DSAC", "MAGARL GAT+GRU+DSAC+CLPP", "GAT+PPO+Masking+Reward", "RL-IoT (PG, fixed attrs)", "Hybrid GAT+PPO+NodeRankingPrior"):
    spec = {s.name: s for s in all_specs(cfg)}[name]
    torch.manual_seed(42); np.random.seed(42); random.seed(42)
    agent = make_agent(cfg, spec, torch.device("cpu"))
    env = make_env(cfg, spec, train, seed=42)
    agent.learn(env, 200, progress=None, reward_fn=training_reward(spec))
    h = hashlib.sha256()
    for k, p in sorted(agent.state_dict().items()):
        h.update(k.encode()); h.update(np.round(p.detach().cpu().numpy().astype(np.float64), 7).tobytes())
    out.append(f"{name}: {h.hexdigest()[:16]}")
print("\n".join(out))
