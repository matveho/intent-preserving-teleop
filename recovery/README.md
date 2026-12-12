# Wall policy recovery

Use [the recovery instructions on main](https://github.com/matveho/intent-preserving-teleop/blob/main/docs/RECOVERY.md) to restore these files into the project root. The archives contain relative paths and can also be extracted with tar on Ubuntu.

| Archive | Contents |
| --- | --- |
| policy | Three deployed checkpoints with normalization and training metadata, Gen3 XML, required meshes and license |
| demonstrations | The original 40 training and 10 validation episodes |
| evaluation | The final paired trial logs, protocol, ratings and exclusion record |
| experiment | The split, collection setup, original training and evaluation source, seeds, recovery cases, metrics, replay and plotting scripts |

Verify the archives with `sha256sum -c SHA256SUMS` from this directory before manual extraction.
