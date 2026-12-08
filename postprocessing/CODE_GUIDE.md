# Code guide

| Location | Role |
|---|---|
| `run_all_analyses.py` | Batch input checks and reconstruction analyses, separated by load case. |
| `run_friction_sensitivity.py` | Independent three-coefficient dovetail-plate sensitivity study. |
| `make_manuscript_figures.py` | Collect and compare completed reconstruction outputs. |
| `study_support/` | Shared preparation, geometry, validation, reporting and manuscript tools. |
| `<model> analysis/analysis_config.json` | Mesh stages, loading, reference states, regions and original-ID mappings. |
| `<model> analysis/framework/` | Model-specific launch and preparation. |
| `<model> analysis/engine/` | Configured numerical routines and plotting. |
| `transverse plate analysis/*.py` | Original transverse-plate torsion implementation, still used by that workflow. |
| `v13_reference/` | Source baseline for engine adaptations and regression checks. |
| `tests/`, `transverse plate analysis/tests/` | Synthetic numerical, workflow and source-preservation checks. |

The original and configured routines are both required. Version numbers in some
module names are retained for imports and regression tests. Historical run
folders, manuscript-editing utilities and generated datasets are not included.

## Input layout

All four reconstruction folders use the same structure:

```text
<model> analysis/
  analysis_config.json
  load_cases/
    torsion/studies/<mesh>/
    compression/studies/<mesh>/
  framework/
  engine/
```

Place the native files directly inside each lettered mesh folder. The two load
cases have independent mesh sequences, outputs and run-state records. There is
no top-level `studies/` input folder. The friction sensitivity cases retain their
separate coefficient-based folders because they compare friction rather than
mesh refinement. The root batch commands and each model's `run_analysis.py`
select the correct input path from `analysis_config.json`; standalone torsion
helper defaults follow the same layout. Engine rebuilding preserves this route.

## Additional manuscript figures

After the corresponding analyses, run the following modules with
`python -m study_support.<module>`; append `--help` for options:

- `hole_stress_comparison_figure`: regional stresses across all four constructs.
- `mesh_convergence_comparison_figure`: regional-mean mesh convergence.
- `implant_stress_roi_figure`: full implant stress views and enlarged peak regions.
- `micromotion_shared_scale_figure`: comparable opening/tangential-motion maxima.
- `implant_averaging_figure`: implant hole numbering and cylindrical averaging regions.
- `midshaft_section_figure`: anterior views of the four integration sections;
  requires completed torsion and compression outputs.

For the figure-display fields and current ROI reports, the main figure command
also accepts `--refresh-views --refresh-nail-rois`. These options read the supplied
native results and regenerate the associated reporting sources.

## PowerPoint-derived illustrations

The model overview, contact/loading diagrams, principal-stress illustrations and
relative-stiffness panel additionally require the original manuscript PowerPoint:

```powershell
python -m study_support.powerpoint_manuscript_figures --powerpoint "path\to\Plate and Nail figures.pptx"
```

Embedded sources are extracted locally to the ignored `figure_sources/` folder.
No presentation or image assets are included in this repository. These panels
reuse the supplied rendered views and manuscript annotations; their fixed
stiffness annotations are not a new FE stiffness calculation. The contour
recolouring preserves the original stress-band membership rather than inferring
new measurements from image colours.
