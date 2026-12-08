# Numerical conventions

Both load cases use `<model> analysis/load_cases/<load>/studies/<mesh>/`.
The model configuration routes each load case independently; the folder change
does not alter the mesh stages, region geometry or numerical definitions.

- **Supported model:** quadratic SOLID187 tetrahedra and opposing six-node
  triangular CONTA174 surfaces. Original ANSYS IDs are retained. Ambiguous
  body/contact assignments, unsupported topology or inconsistent geometry stop
  preparation rather than being inferred from the desired results.
- **Units and loading:** exported coordinates are mm and stresses MPa. Native
  unit declarations and coordinate scale are checked. The configured external
  increments are +10 Nm about global Z for torsion and -2000 N along global Z for
  compression; saved support reactions must check the assumed applied loading.
- **Reference states:** plates use the locked pretension state at time 2 and
  final loading at time 3. Nails use the unloaded initial configuration at time 0
  and final loading at time 2. Time 0 is a defined zero baseline, not a saved RST
  result. Different loading histories require explicit configuration and review.
- **Regional implant stress:** calculate von Mises stress from the mean of the
  four saved corner Cauchy tensors. Regional means are weighted by the full
  volumes of elements intersecting a fixed cylinder; elements are not clipped to
  its boundary. Cylinders have diameter 5.5 mm and height 8 mm for plates or
  12 mm for nails. Plate holes 1-8 and nail round holes 2/3 are assessed; nail
  oval holes 1/4 are labelled only. Plate compression convergence uses hole 8;
  the other studies use hole 3. This is not a Gauss-point integration or a
  single-element peak-stress measure.
- **Micromotion:** use paired opposing surfaces and the reference-to-final
  relative displacement increment. Positive normal motion denotes opening;
  tangential motion is the magnitude of the relative tangential increment, not
  accumulated contact sliding. Dovetails use a three-dimensional quadratic
  surface search. The default accepted pairing coverage is at least 90%.
- **Contact:** pressure records come from saved ECT data; active contact area and
  pair-force checks use CND. Missing ECT is displayed as zero in the requested
  pressure figures only; unavailable numerical values are retained as such.
  Scalar friction and pair resultants do not establish spatial friction torque.
- **Midshaft load sharing:** integrate recovered corner stress tensors over the
  current allograft and implant cross-sections at a fixed global-Z midshaft
  plane. Subtract the reference-state force/moment from the final-state value.
  Qualified contributions are normalized to their combined recovered section
  load. Crossing screws are included where they intersect the section. Geometry,
  quadrature and independent support-equilibrium checks remain active; the
  default force/moment agreement tolerance is 5%. Osteotomy torque transfer is
  not the manuscript load-sharing measure.

The JSON files contain model settings, fixed ROI geometry and source regression
fingerprints. They contain no saved stress, displacement or contact-result
fields. Fixed plate ROI centres/axes are retained to preserve the original study
regions; they are not general geometry definitions for an unrelated implant.
For new models, verify units, IDs, regions, load history and saved states against
ANSYS Mechanical. Review numerical uncertainty before ranking small differences;
passing a diagnostic check alone does not establish predictive accuracy.
