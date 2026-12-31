# HEL training data provenance

This repository publishes the HEL architecture, reusable data-processing interfaces, training code and RFS2 storage implementation. It does not publish a catalogue of the upstream corpora used in a particular local training run.

Exact source identities, upstream URLs, pinned source revisions, raw-file names, checksums, split counts and rights declarations are retained with the local source manifests and immutable RFS2 dataset provenance. They are not listed in this public documentation.

The HEL trainer consumes a prepared immutable RFS2 dataset revision. It does not require upstream corpus identifiers to be embedded in the model architecture or the generic training command. Dataset preparation and training remain separate steps.

Before using any new source, verify its applicable terms and permissions. The repository's software license does not grant rights to third-party source data, and a dataset's license does not automatically determine the license of the model weights. Keep the provenance and rights review attached to the local dataset revision.

Do not remove or rewrite existing RFS2 dataset/model revisions when updating training data. Preserve source indices, split assignments, checksums, parent revisions and model/optimizer lineage.
