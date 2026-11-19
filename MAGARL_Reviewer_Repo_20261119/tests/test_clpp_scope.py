from dataclasses import replace
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch

from config import load_config, set_by_path
from data.episodes import EpisodeBuilder
from env.iot_env import EpisodeIoTEnv
from env.clpp_observation import CLPPObservationEnv
from evaluation.registry import all_specs, PROPOSED_NAME
from evaluation.runner import make_env, make_agent
from models.core import PolicyBackbone, encode_obs, collate
from models.clpp import CrossLayerPolicyPrior, CLPPActorBackbone

torch.set_num_threads(1)

def fixture(n=12, delay=0):
    cfg = load_config(overrides={"experiment.policy_set": "letter15"})   # the base's 15 rows
    for key, val in {'env.max_steps':40,'network.area_size_m':200., 'model.hidden_dim':16,
                     'model.gat_heads':2,'model.gat_layers':1,'model.dropout':0.,
                     'dsac.min_replay_size':4,'dsac.batch_size':4,'dsac.replay_size':32,
                     'observation.delay_steps':delay}.items():
        set_by_path(cfg,key,val)
    ep = EpisodeBuilder(cfg,'train',123).build(0,'uniform','uniform',n)
    spec = next(s for s in all_specs(cfg) if s.proposed)
    return cfg,ep,spec


class CLPPScopeTests(unittest.TestCase):
    def test_registry_and_exclusive_scope(self):
        cfg,ep,spec = fixture()
        specs = all_specs(cfg)
        self.assertEqual(len(specs),15)
        self.assertEqual([s.name for s in specs if s.prior_mode=='clpp'],[PROPOSED_NAME])
        self.assertFalse(any('Admission' in s.name for s in specs))
        hybrid = next(s for s in specs if s.name=='Hybrid GAT+PPO+NodeRankingPrior')
        self.assertEqual(hybrid.prior_mode,'node_ranking')
        for s in specs:
            env=make_env(cfg,s,[ep],0)
            self.assertEqual('clpp_features' in env.reset(),s.proposed)
            if s.family=='heuristic': continue
            agent=make_agent(cfg,s,torch.device('cpu'))
            self.assertEqual(any(isinstance(m,CrossLayerPolicyPrior) for m in agent.modules()),s.proposed)

    def test_adapter_preserves_legacy_dynamics(self):
        for delay in (0,2):
            cfg,ep,spec=fixture(delay=delay)
            old=EpisodeIoTEnv(cfg,[ep],seed=7)
            new=make_env(cfg,spec,[ep],seed=7)
            a,b=old.reset(),new.reset()
            for _ in range(35):
                for k in a: np.testing.assert_array_equal(a[k],b[k])
                batch=collate([encode_obs(b,4)],torch.device('cpu'))
                prior=CrossLayerPolicyPrior()(batch['clpp_features'],batch['action_mask'])[0].numpy()
                np.testing.assert_array_equal(prior,b['heuristic_prior'])
                action=int(np.flatnonzero(a['action_mask']>.5)[0])
                a,ra,da,ia=old.step(action); b,rb,db,ib=new.step(action)
                self.assertEqual(ra,rb); self.assertEqual(da,db); self.assertEqual(ia,ib)

    def test_internal_actor_matches_legacy_logits(self):
        cfg,ep,spec=fixture()
        obs=make_env(cfg,spec,[ep],0).reset()
        batch=collate([encode_obs(obs,4)],torch.device('cpu'))
        torch.manual_seed(2)
        old=PolicyBackbone(cfg,13,15,4,replace(spec,prior_mode='node_ranking')).eval()
        torch.manual_seed(2)
        new=CLPPActorBackbone(cfg,13,15,4,spec).eval()
        for k,v in old.state_dict().items(): torch.testing.assert_close(v,new.state_dict()[k],rtol=0,atol=0)
        torch.testing.assert_close(old.logits(batch),new.logits(batch),rtol=0,atol=0)
        changed=dict(batch,heuristic_prior=torch.zeros_like(batch['heuristic_prior']))
        torch.testing.assert_close(new.logits(changed),new.logits(batch),rtol=0,atol=0)
        self.assertEqual(list(new.clpp.parameters()),[])

    def test_sac_learning_critics_replay_checkpoint(self):
        cfg,ep,spec=fixture()
        env=make_env(cfg,spec,[ep],0)
        torch.manual_seed(3)
        agent=make_agent(cfg,spec,torch.device('cpu'))
        for net in (agent.q1,agent.q2,agent.q1_target,agent.q2_target):
            self.assertIs(type(net),PolicyBackbone)
            self.assertFalse(any(isinstance(m,CrossLayerPolicyPrior) for m in net.modules()))
        before=next(agent.actor.encoder.parameters()).detach().clone()
        agent.learn(env,12)
        metrics=agent.update()
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        self.assertFalse(torch.equal(before,next(agent.actor.encoder.parameters())))
        self.assertIn('clpp_features',agent.replay.buffer[0][0])
        obs=env.reset(); agent.eval(); agent.reset_history()
        action=agent.act(obs,deterministic=True)[0]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.pt';agent.save(path)
            restored=make_agent(cfg,spec,torch.device('cpu'));restored.load(path)
            restored.eval(); restored.reset_history()
            self.assertEqual(action,restored.act(obs,deterministic=True)[0])

    def test_reject_ties_and_invalid_hosts(self):
        m=CrossLayerPolicyPrior();x=torch.zeros(2,3,10,dtype=torch.float64)
        mask=torch.tensor([[1.,1.,0.,1.],[0.,0.,0.,1.]])
        x[0,2,0]=99999
        torch.testing.assert_close(m(x,mask),torch.tensor([[.5,.5,0.,0.],[0.,0.,0.,1.]]))

    def test_replay_snapshot_and_missing_schema(self):
        cfg,ep,spec=fixture();obs=make_env(cfg,spec,[ep],0).reset()
        encoded=encode_obs(obs,4);before=encoded['clpp_features'].copy()
        obs['clpp_features'][:]=123
        np.testing.assert_array_equal(encoded['clpp_features'],before)
        batch=collate([encoded],torch.device('cpu'));del batch['clpp_features']
        with self.assertRaises(ValueError):CLPPActorBackbone(cfg,13,15,4,spec).logits(batch)

    def test_variable_nodes(self):
        for n in (8,40,90):
            cfg,ep,spec=fixture(n=n);obs=make_env(cfg,spec,[ep],0).reset()
            logits=make_agent(cfg,spec,torch.device('cpu')).actor.logits(collate([encode_obs(obs,4)],torch.device('cpu')))
            self.assertEqual(tuple(logits.shape),(1,n+1))
            self.assertTrue(torch.isfinite(logits).all())


if __name__=='__main__': unittest.main()
