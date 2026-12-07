"""Train the deployed ACT/MLP wall ensemble and average overlapping action chunks."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import read_episode
from .task_state import PHASES, encode_state, flat_state, rotation, task_phase


@dataclass
class ACTConfig:
    architecture: str = "act"
    observation_dim: int = 60  # 4 history states * 15 features
    action_dim: int = 6  # xyz linear and angular velocity
    chunk_size: int = 20
    hidden_dim: int = 256
    latent_dim: int = 32
    heads: int = 8
    layers: int = 3
    dropout: float = 0.1
    feature_profile: str = "task-axis-v4"
    history_steps: int = 4
    history_stride: int = 2
    action_target: str = "executed-hole-axis-v4"


class ACT(nn.Module):
    # build the selected action chunk predictor
    def __init__(self, config):
        super().__init__()
        self.config = config
        c = config
        if c.architecture == "mlp":
            layers = []
            width = c.observation_dim
            for _ in range(c.layers):
                layers.extend([nn.Linear(width, c.hidden_dim), nn.GELU(), nn.Dropout(c.dropout)])
                width = c.hidden_dim
            self.mlp = nn.Sequential(*layers, nn.Linear(width, c.chunk_size * c.action_dim))
            return
        self.obs = nn.Linear(c.observation_dim, c.hidden_dim)
        self.action = nn.Linear(c.action_dim, c.hidden_dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, c.hidden_dim))
        # encode expert action chunks into a latent posterior
        self.posterior = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                c.hidden_dim, c.heads, 4 * c.hidden_dim, c.dropout, batch_first=True
            ),
            c.layers,
            enable_nested_tensor=False,
        )
        self.latent_stats = nn.Linear(c.hidden_dim, 2 * c.latent_dim)
        self.latent = nn.Linear(c.latent_dim, c.hidden_dim)
        # condition the decoder on state and latent tokens
        self.context = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                c.hidden_dim, c.heads, 4 * c.hidden_dim, c.dropout, batch_first=True
            ),
            c.layers,
            enable_nested_tensor=False,
        )
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                c.hidden_dim, c.heads, 4 * c.hidden_dim, c.dropout, batch_first=True
            ),
            c.layers,
        )
        self.output = nn.Linear(c.hidden_dim, c.action_dim)
        # one learned query per future control step
        self.queries = nn.Parameter(torch.randn(1, c.chunk_size, c.hidden_dim) * 0.02)
        # sinusoidal positions for posterior and context tokens
        positions = torch.arange(c.chunk_size + 2)[:, None]
        frequencies = torch.exp(
            torch.arange(0, c.hidden_dim, 2) * (-np.log(10000.0) / c.hidden_dim)
        )
        pe = torch.zeros(c.chunk_size + 2, c.hidden_dim)
        pe[:, 0::2] = torch.sin(positions * frequencies)
        pe[:, 1::2] = torch.cos(positions * frequencies[: pe[:, 1::2].shape[1]])
        self.register_buffer("positions", pe[None])

    # observation history -> action chunk and kl loss
    def forward(self, observations, actions=None, valid=None):
        b = len(observations)
        if self.config.architecture == "mlp":
            return self.mlp(observations).reshape(b, self.config.chunk_size, self.config.action_dim), observations.new_zeros(())
        o = self.obs(observations)[:, None]
        kl = observations.new_zeros(())
        if actions is not None:
            # expert actions define the posterior during training
            tokens = torch.cat([self.cls.expand(b, -1, -1), o, self.action(actions)], dim=1)
            # keep state tokens and mask padded action tokens
            padding = torch.cat(
                [torch.zeros(b, 2, dtype=torch.bool, device=observations.device), ~valid], dim=1
            )
            encoded = self.posterior(
                tokens + self.positions[:, : tokens.shape[1]], src_key_padding_mask=padding
            )[:, 0]
            mu, logvar = self.latent_stats(encoded).chunk(2, dim=-1)
            logvar = logvar.clamp(-10, 10)
            # sample the latent while retaining gradients through mu and logvar
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
            # kl divergence to the unit gaussian prior
            kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(-1).mean()
        else:
            # use the prior mean at inference
            z = observations.new_zeros((b, self.config.latent_dim))
        memory = self.context(
            torch.cat([o, self.latent(z)[:, None]], dim=1) + self.positions[:, :2]
        )
        prediction = self.output(self.decoder(self.queries.expand(b, -1, -1), memory))
        return prediction, kl


# mean absolute error over valid action components
def masked_l1(prediction, target, valid):
    return ((prediction - target).abs() * valid[:, :, None]).sum() / (
        valid.sum().clamp_min(1) * target.shape[-1]
    )


class EpisodeDataset:
    # load episode states and executed twists for one split
    def __init__(self, manifest, partition, chunk_size=20):
        self.history_steps, self.history_stride = 4, 2
        manifest = Path(manifest).resolve()
        self.entries = json.loads(manifest.read_text())[partition]
        self.episodes = []
        for entry in self.entries:
            path = manifest.parent / entry["path"]
            meta, rows, _ = read_episode(path)
            if meta["episode_params"]["insertion_layout"] != "horizontal":
                raise ValueError(f"Expected wall demonstration: {path}")
            active = np.array([r["clutch_engaged"] for r in rows], dtype=bool)
            obs = np.array(
                [encode_state(r["observation"]) for r in rows], dtype=np.float32
            )
            actions = np.array([r["executed_action"] for r in rows], dtype=np.float32)
            # remove peg roll then express twists in the hole frame
            for i, row in enumerate(rows):
                axis = rotation(row["observation"]["peg_quat"])[:, 2]
                actions[i, 3:] -= axis * (actions[i, 3:] @ axis)
                frame = rotation(row["observation"]["hole_quat"])
                actions[i, :3] = frame.T @ actions[i, :3]
                actions[i, 3:] = frame.T @ actions[i, 3:]
            phases = np.array([task_phase(r["observation"]) for r in rows])
            # history stops at holds and episode boundaries
            starts = np.zeros(len(rows), dtype=int)
            for i in range(1, len(rows)):
                starts[i] = (
                    i
                    if (
                        not rows[i - 1]["clutch_engaged"]
                        or rows[i]["command_source"] != rows[i - 1]["command_source"]
                    )
                    else starts[i - 1]
                )
            self.episodes.append((obs, actions, active, phases, starts))
        # fixed physical scales shared by training and inference
        self.stats = dict(observation_mean=[0.0] * 15,
            observation_std=[0.05] * 3 + [1.0] * 3 + [0.10] * 3 + [1.0] * 3 + [1.0, 1.0, 40.0],
            action_mean=[0.0] * 6, action_std=[0.05] * 3 + [0.2] * 3)
        self.chunk_size = chunk_size
        # sample only steps with the clutch engaged
        self.indices = [np.flatnonzero(e[2]) for e in self.episodes]
        self.cumulative = np.cumsum([len(indices) for indices in self.indices])
        # keep separate episode pools within each task phase
        self.phase_pools = {p: [] for p in PHASES}
        offset = 0
        for e, indices in zip(self.episodes, self.indices):
            for phase in PHASES:
                pool = np.flatnonzero(e[3][indices] == phase) + offset
                if len(pool):
                    self.phase_pools[phase].append(pool)
            offset += len(indices)

    # number of eligible control steps
    def __len__(self):
        return int(self.cumulative[-1])

    # index -> (observation_history, action_chunk, valid_mask)
    def __getitem__(self, index):
        episode = int(np.searchsorted(self.cumulative, index, side="right"))
        offset = index - (int(self.cumulative[episode - 1]) if episode else 0)
        start = int(self.indices[episode][offset])
        obs, act, active, _, starts = self.episodes[episode]
        # reuse the segment start when history is short
        history = np.maximum(
            start - np.arange(self.history_steps - 1, -1, -1) * self.history_stride, starts[start]
        )
        o = (
            (obs[history] - self.stats["observation_mean"]) / self.stats["observation_std"]
        ).ravel()
        stop = min(len(act), start + self.chunk_size)
        target = np.zeros((self.chunk_size, 6), dtype=np.float32)
        valid = np.zeros(self.chunk_size, dtype=bool)
        target[: stop - start] = (act[start:stop] - self.stats["action_mean"]) / self.stats[
            "action_std"
        ]
        # mask padding and stop targets at the first hold
        valid[: stop - start] = np.logical_and.accumulate(active[start:stop])
        return o.astype(np.float32), target, valid

    # sample phases then episodes then control steps uniformly
    def sample_indices(self, rng, count):
        phases = [p for p in PHASES if self.phase_pools[p]]
        result = []
        for _ in range(count):
            pools = self.phase_pools[phases[int(rng.integers(len(phases)))]]
            pool = pools[int(rng.integers(len(pools)))]
            result.append(pool[int(rng.integers(len(pool)))])
        return np.asarray(result)

    # indices -> stacked tensors on the training device
    def batch(self, indices, device):
        values = list(zip(*(self[int(i)] for i in indices)))
        return tuple(torch.as_tensor(np.stack(value), device=device) for value in values)


class ACTPolicy:
    # restore model and normalization from a project checkpoint
    def __init__(self, checkpoint, device="cpu", temporal_decay=0.1):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.config = ACTConfig(**saved["model_config"])
        self.stats = saved["normalization"]
        self.model = ACT(self.config).to(device)
        self.model.load_state_dict(saved["model"])
        self.model.eval()
        self.device = device
        self.decay = temporal_decay
        self.reset()

    # clear temporal history at trial boundaries
    def reset(self):
        self.history, self.states, self.t = [], [], 0
        self.last_stamp = None

    # observation -> action chunk in the robot base frame
    @torch.inference_mode()
    def chunk(self, observation):
        flat = flat_state(observation)
        stamp = (flat["step_index"], flat["timestamp"])
        # append each new state once and clear history after reset
        if self.last_stamp is not None and stamp[0] < self.last_stamp[0]:
            self.reset()
        if stamp != self.last_stamp:
            self.states.append(encode_state(observation))
            self.states = self.states[
                -((self.config.history_steps - 1) * self.config.history_stride + 1) :
            ]
            self.last_stamp = stamp
        indices = np.maximum(
            len(self.states)
            - 1
            - np.arange(self.config.history_steps - 1, -1, -1) * self.config.history_stride,
            0,
        )
        o = (
            (np.asarray(self.states)[indices] - self.stats["observation_mean"])
            / self.stats["observation_std"]
        ).ravel()
        prediction, _ = self.model(
            torch.as_tensor(o, dtype=torch.float32, device=self.device)[None]
        )
        # undo normalization and rotate twists back into the base frame
        actions = prediction[0].cpu().numpy() * self.stats["action_std"] + self.stats["action_mean"]
        frame = rotation(flat["hole_quat"])
        actions[:, :3] = actions[:, :3] @ frame.T
        actions[:, 3:] = actions[:, 3:] @ frame.T
        # discard roll about the peg axis after inference
        axis = rotation(flat["peg_quat"])[:, 2]
        actions[:, 3:] -= (actions[:, 3:] @ axis)[:, None] * axis
        return actions

    # combine overlapping chunks at the current control step
    def aggregate(self, chunk):
        self.history.append((self.t, chunk))
        self.history = [(t, c) for t, c in self.history if self.t - t < len(c)]
        # weight recent predictions more heavily
        weights = np.array([np.exp(-self.decay * (self.t - t)) for t, _ in self.history])
        actions = np.array([c[self.t - t] for t, c in self.history])
        self.t += 1
        return np.average(actions, axis=0, weights=weights)


class ACTEnsemble:
    # load independently trained policy members
    def __init__(self, checkpoints, device="cpu"):
        self.members = [ACTPolicy(p, device) for p in checkpoints]

    # clear history for all members
    def reset(self):
        for member in self.members:
            member.reset()

    # observation -> mean action and normalized disagreement
    def predict(self, observation):
        chunks = np.stack([m.chunk(observation) for m in self.members])
        flat = flat_state(observation)
        # rotate normalization scales into the base frame
        scales = []
        for member in self.members:
            scale = np.asarray(member.stats["action_std"])
            frame = rotation(flat["hole_quat"])
            scale = np.r_[np.sqrt(frame**2 @ scale[:3]**2), np.sqrt(frame**2 @ scale[3:]**2)]
            scales.append(scale)
        scale = np.maximum(np.mean(scales, axis=0), 1e-4)
        # normalize spread to compare translation and rotation
        disagreement = (chunks.std(0) / scale) ** 2
        # weight near term disagreement more heavily
        weights = np.exp(-0.1 * np.arange(chunks.shape[1]))
        weights /= weights.sum()
        translation = float(np.sqrt(np.sum(weights * disagreement[:, :3].mean(-1))))
        angular = float(np.sqrt(np.sum(weights * disagreement[:, 3:].mean(-1))))
        # temporally average each member before averaging across members
        near = np.stack([member.aggregate(chunk) for member, chunk in zip(self.members, chunks)])
        return dict(
            action=near.mean(0),
            uncertainty=float(np.hypot(translation, angular)),
            translation_disagreement=translation,
            rotation_disagreement=angular,
        )
