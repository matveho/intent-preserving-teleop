#!/usr/bin/env python3
"""Full ensemble: ACT at step 7000 and two MLPs at step 6000."""
import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch

from intent_preserving_teleop.data import FEATURE_FIELDS, read_episode, sha256
from intent_preserving_teleop.learning import ACT, ACTConfig, EpisodeDataset, masked_l1

# member = (architecture, seed, learning_rate, kl_weight, steps)
MEMBERS = {"act": ("act", 0, 1e-4, 1.0, 7000),
           "mlp": ("mlp", 0, 3e-4, 0.0, 6000),
           "mlp-seed1": ("mlp", 1, 3e-4, 0.0, 6000)}
# frozen episode ids and train validation assignments
MANIFEST = ROOT / "runs/campaign-20261205T221558/snapshot/data/splits/wall.json"


# train one member
def train(member, manifest, output, device):
    architecture, seed, lr, kl_weight, steps = MEMBERS[member]
    # keep eachin a new directory
    output = output / member
    output.mkdir(parents=True, exist_ok=False)
    # seed initialization dropout and latent sampling
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # limit cpu contention between training jobs
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    # use deterministic gpu operations
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    # episode splits stay separate when constructing histories and chunks
    training = EpisodeDataset(manifest, "train")
    validation = EpisodeDataset(manifest, "validation")
    # defaults use 4 states of 15 values and chunks of 20 twists
    config = ACTConfig(architecture=architecture)
    model = ACT(config).to(device)
    # adamw for weight decay to both architectures
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # seperate batch sampling from model randomness
    rng = np.random.default_rng(seed)
    # fixed validation samples make successive losses comparable
    indices = np.linspace(0, len(validation) - 1, min(2048, len(validation)), dtype=int)
    # retain simulator settings from the recorded demonstrations
    meta, _, _ = read_episode(manifest.parent / training.entries[0]["path"])
    # record stuff
    settings = dict(member=member, seed=seed, lr=lr, kl_weight=kl_weight, steps=steps,
        batch_size=64, normalization="physical-v1", balanced_phases=True,
        model_config=asdict(config), torch_version=torch.__version__, numpy_version=np.__version__,
        training_episode_ids=[e["episode_id"] for e in training.entries])
    (output / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    # identify the exact split in each checkpoint
    digest = sha256(manifest)
    started, step = time.monotonic(), 0

    # save weights normalization and config for inference
    def save():
        payload = dict(model=model.state_dict(), model_config=asdict(config),
            normalization=training.stats, feature_fields=list(FEATURE_FIELDS),
            training_config=settings, deployment_episode_config=meta["config"],
            manifest_sha256=digest, step=step)
        # replace the previous checkpoint only after the new file is complete
        temporary = output / "policy.tmp"
        torch.save(payload, temporary)
        temporary.replace(output / "policy.pt")

    with (output / "metrics.jsonl").open("w", buffering=1) as log:
        try:
            for step in range(1, steps + 1):
                model.train()
                observations, targets, valid = training.batch(training.sample_indices(rng, 64), device)
                prediction, kl = model(observations, targets, valid)
                reconstruction = masked_l1(prediction, targets, valid)
                loss = reconstruction + kl_weight * kl

                # stop before invalid gradients update the weights
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")

                # clear previous gradients before backpropagation
                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                # cap the combined grad norm at 1
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                # evaluate and checkpoint at step 1 every 500 steps and the final step
                if step == 1 or step % 500 == 0 or step == steps:
                    # disable dropout for validation
                    model.eval()
                    total, count = 0.0, 0

                    # validation needs no gradients
                    with torch.inference_mode():
                        for offset in range(0, len(indices), 64):
                            vo, va, vm = validation.batch(indices[offset:offset + 64], device)
                            # omit expert actions so act uses its inference latent z = 0
                            vp, _ = model(vo)

                            # aggregate error over valid action components across batches
                            total += float(((vp - va).abs() * vm[:, :, None]).sum())
                            count += int(vm.sum()) * 6

                    # report normalized l1 separately from the kl training term
                    record = dict(step=step, train_l1=float(reconstruction.detach()),
                        kl=float(kl.detach()), validation_l1=total / count,
                        elapsed_s=time.monotonic() - started)
                    log.write(json.dumps(record) + "\n")
                    print(member, json.dumps(record), flush=True)
                    save()

        except KeyboardInterrupt:
            save()
            raise
    return output / "policy.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member", choices=MEMBERS, help="Omit to train all three members")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/retrained-wall")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for member in [args.member] if args.member else MEMBERS:
        train(member, args.manifest.resolve(), args.output, device)


if __name__ == "__main__":
    main()
