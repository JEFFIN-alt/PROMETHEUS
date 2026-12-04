# Architectural amendments, Engineering Review 002

The user accepted the M0 and foundational M1 results and authorized M001-P to correct the portability gaps. Engineering Review 001 remains historical evidence. The original MASTER_SPEC.md remains the source specification.

M001-P implements programmatic dataset and model registration, validated image and class metadata, the single-label image classification task, a configurable local hardware profile, and local execution and artifact boundaries. The five requested synthetic shapes are covered on CPU and CUDA. Fashion-MNIST remains an adapter with a training-only source partition. The built-in CNN and linear family both accept validated input and target metadata.

The hardware profile supplies execution defaults and advisory RAM/VRAM budgets. CPU availability, disk admission, batch-boundary elapsed time and the local single-GPU lock are separate controls. Capability discovery reports resources visible to the process. Training hardware and deployment benchmark targets remain distinct.

Configuration, result, dataset metadata and split records carry independent version 1 markers. Unversioned configuration input uses compatible defaults and is written as a new versioned record. Legacy results and splits remain historical files without fabricated metadata. Checkpoint schema 1 retains its fields, canonical configuration and split checks, and restricted CPU-mapped loader. New writers add model, task and dataset metadata. Legacy loaders can inspect read-compatible artifacts, but legacy checkpoints lack the provenance required for future automatic resume.

The current backend is one local process and uses the local Linux filesystem. Remote execution, distributed execution, new modalities, production image-folder ingestion and M2 persistence remain future work. See M2_AMENDMENTS_002.md for the approved design direction and M001P_REPORT.md for verification.
