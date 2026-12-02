# Release maintenance

Build source and wheel distributions from a clean checkout. See [installation and checks](REPRODUCE.md) and [source provenance](PROVENANCE.md).

1. Run the CPU reference tests and available GPU correctness tests. Record the checkpoint, backend and hardware for each measured result.
2. Inspect the tracked files, Git history and distribution contents for credentials, local files and restricted material. Include the project MIT license and the applicable third-party notices.
3. Keep model assets, datasets, precomputed bases, runtime logs and example-level outputs outside the distributions. Review their respective terms before releasing any additional artifacts.
4. Cite the paper's published numbers by version and report newly measured package results with their own environment and protocol.

Full paper replication requires matching calibration artifacts or verified regenerated equivalents, evaluation cohorts, and the stated numerical and performance backends. The package's measured validation scope is in [Validation](VALIDATION.md).
