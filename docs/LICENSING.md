# License review

Project licensing and public distribution are pending approval. The candidate carries no new project license. The FLA notice applies to that external dependency. Third-party software and model/data terms are recorded in [Third-party notices](../THIRD_PARTY_NOTICES.md).

A practical option is Apache-2.0 for SPARE-owned source, subject to approval by all relevant rights holders. It aligns with several inference ecosystems and provides express patent terms. MIT is an alternative if the rights holders prefer a shorter permissive license. Select the license and copyright statement after assessing contributor, institutional, contractual and patent obligations.

| Scope | Approval needed |
|---|---|
| Hybrid adapters, compact kernels, research harness | Confirm contributor ownership and redistribution grants, including collaborator or institutional rights and code shared between research and upstream proposals. |
| Experimental scripts and tests | Confirm the applicable project grant and review inherited code and notices file by file. |
| State PCA tensors, spectral scores and rank maps | Confirm permission to redistribute outputs derived from the weights and calibration corpus. The candidate records identity hashes and provides local regeneration. |
| Raw prompts, datasets, model weights, tokenizer files and logs | Keep them external. Obtain source assets under their terms and review any future artifact release independently. |
| Paper figures or excerpts | The candidate links the paper. Redistribution of figures and text requires its own review. |

Earlier private-collaboration authorization does not establish a public redistribution grant.
