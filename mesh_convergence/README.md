# Mesh convergence data

`mesh_convergence_data.xlsx` is the original workbook, one sheet per model (transverse plate, dovetail plate, transverse nail, dovetail nail, intact femur), each with a 10 Nm torsion and a 2000 N compression block. `csv/` contains the same values, one file per model and load case, with machine-readable column names. No values were changed in the conversion; `N/A` is written as `NA`.

Each row is one refinement step (`case`, `simulation_id`) and records:

- mesh settings: element shape and order, global and local sizing (mm) and the refined regions;
- `number_of_elements`;
- mesh quality: percentage of elements with aspect ratio below 3, maximum corner angle between 30° and 150°, and Jacobian ratio above 0.7;
- maximum and minimum principal stress on the osteotomy surface (MPa);
- displacement of reference points on the femoral head and greater trochanter (mm): X and Y components under torsion, used to compute the rotation angle; total displacement of the femoral head under compression.

Columns ending in `_rel_change` give the change relative to the previous refinement step as a **fraction** (0.05 = 5%). In the workbook these columns are headed `% Error` but are stored as fractions.

The convergence criterion in the article is a relative change below 5% between successive refinements, or for stresses an absolute change below 1 MPa. The final meshes used in the article are listed in Supplementary Tables S1 and S2.

Convergence of the regional volume-weighted mean implant stress (Supplementary Figs. S5 and S7) is computed by the post-processing code from the ANSYS result files (`postprocessing/`, `mesh_convergence.py`) and is not part of this workbook.
