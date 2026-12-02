# Publication checklist

The candidate uses a standalone Git root and can serve as the source tree for a new repository after approval.

1. Review [provenance](PROVENANCE.md), obtain contributor and institutional rights confirmation, and approve the project license. Approve calibration derivatives separately if they will be published.
2. Review the final file allowlist. Run a dedicated secret scanner over the entire new Git history and scan the wheel and source archive. Review public metadata, notices and generated artifacts separately.
3. Validate an isolated installation from the intended release artifact. Rerun the checkpoint smoke tests, the desired quality coverage and the performance procedure on declared hardware. Publish only measurements collected under identified conditions.
4. After explicit publication approval, create a new repository with `src/spare/`, `tests/`, `configs/`, `docs/` and `notices/` at their current paths. Add the approved LICENSE and copyright metadata. Add CI for the CPU suite and an opt-in GPU workflow with external model artifacts.
5. Push only the audited new history to that repository after a final review. Choose public visibility and any release tag only after approval. Retain the older private repository and its visibility.

A full paper reproduction also needs an approved way to obtain exact calibration tensors or validate regenerated equivalents, original held-out cohort identities and Granite backend/batch-policy parity. Link to source models and datasets with a clear account of coverage and terms.
