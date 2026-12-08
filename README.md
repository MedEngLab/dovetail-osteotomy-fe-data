# Dovetail osteotomy finite element study: geometry, mesh convergence data and post-processing code

Data and code accompanying:

> Kristensen AM, Nielsen CL, Cukovic S, Baad-Hansen T, Subburaj K. Interlocking dovetail osteotomies improve torsional mechanics across plate- and nail-stabilized intercalary allograft reconstructions: a finite element proof-of-concept study. *Medical Engineering & Physics* (under review).

Dataset DOI: [10.5281/zenodo.24841080](https://doi.org/10.5281/zenodo.24841080)

## Study in brief

Five finite element models of a femur were analyzed: an intact femur, and a 100 mm mid-diaphyseal intercalary allograft reconstruction with transverse or dovetail osteotomies at both host-graft junctions, each stabilized with a lateral plate or an intramedullary nail. The models were solved in ANSYS Mechanical 2024 R1 under 10 Nm torsion and 2000 N axial compression. A separate friction-coefficient sensitivity study (0.2, 0.4, 0.6) was run on the dovetail plate model under torsion.

## Contents

| Folder | Contents |
|---|---|
| `geometry/` | STEP geometry of the intact femur and of the transverse and dovetail plate reconstructions (host bone, allograft, plate and screws). See `geometry/README.md`. |
| `mesh_convergence/` | Mesh convergence data for all five models under both load cases: element counts, mesh quality, interface principal stresses and femoral displacements at each refinement step. Original workbook and one CSV per model and load case. See `mesh_convergence/README.md`. |
| `postprocessing/` | Python code that reads the solved ANSYS result files and computes regional implant stress, interfacial micromotion, contact quantities and midshaft load sharing, and generates the manuscript figures. See `postprocessing/README.md`, `METHODS.md`, `CODE_GUIDE.md` and `VALIDATION.md`. |

## Not included

- **Solved finite element models and ANSYS result files** (approximately 100 GB). The post-processing code requires these as input (`file.rst`, `ds.dat`, `file.cnd`, `file.mntr`, `file0.err` for each mesh).
- **Intramedullary nail reconstruction geometry.** The nail model was designed from the dimensions of a commercially available implant.

Both are available from the corresponding author upon reasonable request.

## Source imaging data

The femur geometry was segmented from a CT scan in The Cancer Genome Atlas Sarcoma collection (TCGA-SARC) of The Cancer Imaging Archive (TCIA). Users of the femur geometry should cite the TCGA-SARC collection and TCIA (Clark K, et al. *J Digit Imaging* 2013;26:1045–1057, doi:10.1007/s10278-013-9622-7), and follow the TCIA data usage policy, including not attempting to identify the individual from whom the data were obtained.

## Software

- Segmentation: Mimics 26.0 (Materialise). Surface processing: Fusion 360 (Autodesk). Assembly: SolidWorks 2023/2025 (Dassault Systèmes).
- Meshing and solution: ANSYS Mechanical 2024 R1, quadratic tetrahedral elements (SOLID187) with CONTA174 contact elements.
- Post-processing: Python 3.12 with `ansys-mapdl-reader`, NumPy, SciPy, PyVista, VTK and Matplotlib (versions in `postprocessing/requirements-lock.txt`).

## Licenses

- Code in `postprocessing/`: MIT License (`LICENSE`).
- Geometry and data in `geometry/` and `mesh_convergence/`: Creative Commons Attribution 4.0 International (`LICENSE-DATA`).

## Citation

Please cite the article above and this dataset (`CITATION.cff`).

## Contact

Karupppasamy Subburaj, Department of Mechanical and Production Engineering, Aarhus University, Denmark. subburaj@mpe.au.dk
