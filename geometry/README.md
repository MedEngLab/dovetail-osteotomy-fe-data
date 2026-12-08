# Geometry

STEP files (ISO 10303-21) exported from the assembled models before meshing. Units are millimeters. All files share the global coordinate system used in the finite element analyses: the femoral diaphyseal axis is inclined 11° to the global Z-axis in the frontal plane, with the distal end medial.

| File | Contents |
|---|---|
| `femur_intact.step` | Intact femur: hollow cortical shell with a uniform 6 mm wall, offset inward from the segmented periosteal surface. Cancellous bone omitted. Source CT: TCGA-SARC subject TCGA-QQ-A8VF. |
| `transverse_osteotomy_plate.step` | Proximal host bone, 100 mm allograft and distal host bone with transverse osteotomies; lateral plate (198 × 20 × 3.8 mm) and eight M4 bicortical screws. |
| `dovetail_osteotomy_plate.step` | As above with dovetail osteotomies at both host-graft junctions (tenon head width 15.5 mm, height 10 mm, neck width 9.5 mm, angle 73°, transition radius 2.5 mm). |

The host-graft interfaces are modeled with ideal apposition (no gap or mismatch). Material properties, contact definitions, loading and boundary conditions are described in the article.

The two intramedullary nail reconstructions are not included because the nail was designed from the dimensions of a commercially available implant. They are available from the corresponding author upon reasonable request.
