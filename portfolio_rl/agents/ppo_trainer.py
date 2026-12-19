"""ppo_trainer.py — PPO with GPU support, progress bar, resume."""
import torch, torch.nn as nn, torch.optim as optim
import numpy as np, os


class PPOTrainer:
    def __init__(self, policy, env, lr=3e-4, gamma=0.99, gae_lambda=0.95,
                 clip_eps=0.2, ent_coef=0.01, vf_coef=0.5,
                 n_steps=512, n_epochs=10, batch_size=128, device="cpu"):
        self.policy  = policy.to(device)
        self.env     = env
        self.device  = device
        self.gamma   = gamma
        self.gae_lam = gae_lambda
        self.clip    = clip_eps
        self.ent_c   = ent_coef
        self.vf_c    = vf_coef
        self.n_steps = n_steps
        self.n_epochs= n_epochs
        self.bs      = batch_size
        self.optim   = optim.Adam(policy.parameters(), lr=lr, eps=1e-5)
        self.sched   = optim.lr_scheduler.CosineAnnealingLR(
            self.optim, T_max=1000, eta_min=1e-5)

    def collect_rollout(self):
        obs_buf, act_buf, rew_buf = [], [], []
        lp_buf, val_buf, done_buf = [], [], []
        attn_buf = []
        obs  = self.env.reset()
        if isinstance(obs, tuple): obs = obs[0]
        done = False
        ep_rews = []
        for _ in range(self.n_steps):
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            with torch.no_grad():
                result = self.policy.get_action_and_value(obs_t)
                if len(result) == 5:
                    action, lp, _, value, attn_w = result
                    attn_buf.append(attn_w.cpu().numpy())
                else:
                    action, lp, _, value = result
            action_np = action.squeeze(0).cpu().numpy()
            step_out  = self.env.step(action_np)
            next_obs, reward, done = step_out[0], step_out[1], step_out[2]
            obs_buf.append(obs); act_buf.append(action_np)
            rew_buf.append(reward); lp_buf.append(lp.squeeze(0).item())
            val_buf.append(value.squeeze(0).item())
            done_buf.append(done); ep_rews.append(reward)
            obs = next_obs
            if done:
                obs = self.env.reset()
                if isinstance(obs, tuple): obs = obs[0]
                done = False
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        with torch.no_grad():
            last_val = self.policy.get_action_and_value(obs_t)[3].squeeze(0).item()
        advantages = np.zeros(self.n_steps, np.float32)
        gae = 0.0
        for t in reversed(range(self.n_steps)):
            nv = 0.0 if done_buf[t] else (last_val if t==self.n_steps-1 else val_buf[t+1])
            delta = rew_buf[t] + self.gamma*nv - val_buf[t]
            gae   = delta + self.gamma*self.gae_lam*(0 if done_buf[t] else gae)
            advantages[t] = gae
        returns = advantages + np.array(val_buf, np.float32)
        return (np.array(obs_buf, np.float32), np.array(act_buf, np.float32),
                advantages, returns, np.array(lp_buf, np.float32),
                attn_buf if attn_buf else None, float(np.mean(ep_rews)))

    def update(self, obs, actions, advantages, returns, old_log_probs):
        obs       = torch.FloatTensor(obs).to(self.device)
        actions   = torch.FloatTensor(actions).to(self.device)
        advantages= torch.FloatTensor(advantages).to(self.device)
        returns   = torch.FloatTensor(returns).to(self.device)
        old_lp    = torch.FloatTensor(old_log_probs).to(self.device)
        advantages= (advantages-advantages.mean())/(advantages.std()+1e-8)
        total_pg, total_vf, total_ent, nb = 0,0,0,0
        for _ in range(self.n_epochs):
            for start in range(0, len(obs), self.bs):
                mb  = torch.randperm(len(obs))[start:start+self.bs]
                res = self.policy.get_action_and_value(obs[mb], actions[mb])
                _, new_lp, ent, val = res[0], res[1], res[2], res[3]
                ratio   = torch.exp(new_lp - old_lp[mb])
                pg_loss = torch.max(-advantages[mb]*ratio,
                                    -advantages[mb]*torch.clamp(ratio,1-self.clip,1+self.clip)).mean()
                vf_loss = 0.5*(val - returns[mb]).pow(2).mean()
                loss = pg_loss + self.vf_c*vf_loss - self.ent_c*ent.mean()
                self.optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optim.step()
                total_pg += pg_loss.item(); total_vf += vf_loss.item()
                total_ent += ent.mean().item(); nb += 1
        self.sched.step()
        return {"pg": total_pg/nb, "vf": total_vf/nb, "ent": total_ent/nb}

    def train(self, total_timesteps=1_000_000, log_interval=10, save_path=None):
        step, rid = 0, 0
        while step < total_timesteps:
            obs, acts, adv, ret, old_lp, _, mean_rew = self.collect_rollout()
            losses = self.update(obs, acts, adv, ret, old_lp)
            step += self.n_steps; rid += 1
            if rid % log_interval == 0:
                pct = 100*step/total_timesteps
                bar = "#"*int(pct//5) + "-"*(20-int(pct//5))
                gpu = ""
                if self.device == "cuda":
                    gpu = f" | GPU:{torch.cuda.memory_allocated()/1024**2:.0f}MB"
                print(f"  [{bar}]{pct:5.1f}%  step={step:>8} "
                      f"| rew={mean_rew:+.5f} | pg={losses['pg']:.4f}{gpu}")
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(self.policy.state_dict(), save_path)
            print(f"  Saved: {save_path}")

    def evaluate(self, env):
        """
        Fully deterministic evaluation using Dirichlet MEAN not sample().
        
        During training: policy uses sample() for exploration (stochastic).
        During evaluation: policy uses alpha/sum(alpha) — the mean.
        
        The mean is:
          1. Deterministic — same obs always produces same action
          2. Optimal — expected value of the distribution
          3. Reproducible — no dependence on random state
        
        This fixes the bug where ST-Attn showed different values
        (Rs.88,884 / Rs.99,570 / Rs.274,490) across runs.
        """
        import torch
        self.policy.eval()
        obs = env.reset()
        if isinstance(obs, tuple): obs = obs[0]
        done = False
        port_rets, weights, attns = [], [], []
        has_det = hasattr(self.policy, 'get_deterministic_action')
        while not done:
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            with torch.no_grad():
                if has_det:
                    # Use deterministic mean action — reproducible
                    det = self.policy.get_deterministic_action(obs_t)
                    if isinstance(det, tuple):
                        act, attn_w = det
                        attns.append(attn_w.cpu().numpy())
                    else:
                        act = det
                else:
                    # Fallback: use sample (old behaviour)
                    res = self.policy.get_action_and_value(obs_t)
                    act = res[0]
                    if len(res) == 5: attns.append(res[4].cpu().numpy())
            action_np = act.squeeze(0).cpu().numpy()
            step_out  = env.step(action_np)
            obs, _, done = step_out[0], step_out[1], step_out[2]
            info = step_out[3]
            port_rets.append(info["portfolio_return"])
            weights.append(info["weights"])
        self.policy.train()
        return np.array(port_rets), np.array(weights), attns