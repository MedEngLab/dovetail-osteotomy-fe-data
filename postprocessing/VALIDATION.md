# Validation

Checked on Windows with Python 3.12 and the locked package versions.

- 128 tests passed: 85 shared/workflow tests and 43 retained transverse-plate
  regression tests. Checks include independent load-case routing, fixed regions,
  optional solver logs, numerical kernels and portable figure sources.
- All eight configured reconstruction/load-case checks passed with synthetic data.
- All four engines rebuilt to the same delivered Python sources. Standalone
  torsion defaults and the supported launchers use the new input layout.
- Empty-input torsion, compression and friction preflights returned the expected
  missing-input status. Reconstruction checks addressed the new load-case folders
  without reading the original dataset.
- The original study dataset was unchanged. Handover contents exclude native
  solver files, exported meshes, runtime records, numerical tables and images.
- The Word guide passed XML, relationship and native Office-package checks. Arial
  coverage, column widths and estimated page layout were checked. No connected
  Word preview was available; layout estimates are not a native Word rendering.

The 8 December 2026 checks ran in a separate temporary checkout. No ANSYS solution
or full native-result extraction was repeated. Synthetic tests establish code
behaviour, not independent validation of the FE model. Scientific source checks
allow only the documented default-path substitution where applicable; all other
protected source bytes remain checked against the retained study references.
The fixed region geometry and numerical definitions are unchanged.

The earlier portable-PowerPoint check reproduced the supplied embedded images
and transformations and rendered the contact and stiffness panels. Image assets
remain separate inputs and are not included in the repository.
