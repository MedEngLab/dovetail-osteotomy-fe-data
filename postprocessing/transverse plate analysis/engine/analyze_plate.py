"""One-study-at-a-time plate stress analysis using mesh cells and cylinder ROIs.

Input: a plate-only VTU mesh with cell array 'von_mises_MPa'.
Coordinates must be in millimetres; cell volumes are computed from mesh geometry.
The selection includes an element when its convex node hull intersects the ROI.
Curved higher-order elements are approximated by their node convex hulls.
"""

from model_runtime import (SETTINGS, CASES, SIZES, ROLES, BODY_REFS, BONE_REFS, BODY_LABELS, PROXIMAL_REF, DISTAL_REF, GRAFT_REF, IMPLANT_REF, EXPECTED_HOLE_IDS, INTERFACE_PAIRS, SELECTED_CONTACT_IDS, LOAD_DESCRIPTION, selected_contact_ids, state_time, refinement_text)

# Use standard library utilities for paths, JSON, CSV and CLI argument parsing.
import argparse
import csv
import json
from pathlib import Path

# Use NumPy for numerical arrays, vector products and basic statistics.
from metric_utils import volume_weighted_median
import numpy as np
# Use PyVista/VTK to load the FE mesh, access individual cells and calculate volumes.
import pyvista as pv
# Use the convex hull to describe a finite element as half-space inequalities.
from scipy.spatial import ConvexHull, QhullError
# Use linear programming and constrained minimization for cylinder intersections.
from scipy.optimize import linprog, minimize, LinearConstraint, Bounds


# Define the stress field that must exist as an element/cell result in the VTU file.
STRESS_FIELD = "von_mises_MPa"
# Define a small distance tolerance in mm for tests close to a region boundary.
GEOMETRIC_TOL_MM = 1.0e-6


def cylinder_basis(axis):
    """Return three orthonormal vectors, the third parallel to the cylinder axis."""
    # Convert the input direction into a 3D vector of floating-point numbers.
    w = np.asarray(axis, dtype=float)
    # Reject a zero-length direction.
    if np.linalg.norm(w) == 0:
        raise ValueError("Cylinder axis cannot have zero length")
    # Normalize the direction vector.
    w = w / np.linalg.norm(w)
    # Pick a reference vector that is not nearly parallel to the axis.
    reference = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    # Make the first transverse vector perpendicular to the axis.
    u = np.cross(w, reference)
    # Normalize that first transverse vector.
    u = u / np.linalg.norm(u)
    # Create the second transverse vector.
    v = np.cross(w, u)
    # Return a 3x3 basis matrix whose columns are the local x, y and z directions.
    return np.column_stack((u, v, w))


def cylinder_intersects_cell(points, center, basis, radius, half_height):
    """Test a convex approximation of a 3D cell against a finite solid cylinder."""
    # Express all node positions in cylinder-local coordinates (x, y, z).
    p = (np.asarray(points, dtype=float) - center) @ basis
    # Remove any exact duplicate node locations.
    p = np.unique(p, axis=0)
    # Reject cells entirely above or below the cylinder end caps.
    if p[:, 2].min() > half_height + GEOMETRIC_TOL_MM or p[:, 2].max() < -half_height - GEOMETRIC_TOL_MM:
        return False
    # Reject cells whose local bounding box is wholly beyond the cylinder radius.
    closest_x = np.clip(0.0, p[:, 0].min(), p[:, 0].max())
    closest_y = np.clip(0.0, p[:, 1].min(), p[:, 1].max())
    if closest_x**2 + closest_y**2 > (radius + GEOMETRIC_TOL_MM)**2:
        return False
    # Accept immediately if any FE node lies inside the finite cylinder.
    if np.any((p[:, 0] ** 2 + p[:, 1] ** 2 <= (radius + GEOMETRIC_TOL_MM) ** 2) &
              (np.abs(p[:, 2]) <= half_height + GEOMETRIC_TOL_MM)):
        return True
    # Compute a convex hull of the nodes; straight-sided solid elements are convex.
    try:
        hull = ConvexHull(p)
    # Degenerate elements cannot be assessed reliably and must be fixed in the export.
    except QhullError as exc:
        raise ValueError("Degenerate/non-3D FE cell encountered") from exc
    # A @ x <= b describes the FE hull as linear inequalities.
    A = hull.equations[:, :3]
    b = -hull.equations[:, 3]
    # Restrict z to the finite cylinder's height; x and y remain unbounded.
    bounds = [(None, None), (None, None), (-half_height, half_height)]
    # Find any point shared by the hull and the cylinder's axial slab.
    feasible = linprog(np.zeros(3), A_ub=A, b_ub=b, bounds=bounds, method="highs")
    # If there is no intersection even with the infinite-radius slab, reject the cell.
    if not feasible.success:
        return False
    # Minimize squared radial distance to the cylinder's axis within that intersection.
    def radial_squared(x):
        return x[0] * x[0] + x[1] * x[1]
    # Provide the exact gradient to improve numerical convergence.
    def radial_gradient(x):
        return np.array([2.0 * x[0], 2.0 * x[1], 0.0])
    # Apply hull inequalities as a vector constraint for SLSQP.
    constraints = [{"type": "ineq", "fun": lambda x: b - A @ x,
                    "jac": lambda x: -A}]
    # Solve the small constrained optimization problem in local xyz coordinates.
    result = minimize(radial_squared, feasible.x, jac=radial_gradient,
                      bounds=bounds, constraints=constraints,
                      method="SLSQP", options={"ftol": 1e-11, "maxiter": 200})
    # SLSQP occasionally reports a positive directional derivative near a hull boundary.
    # First check whether the returned point actually certifies an intersection.
    def feasible_point(x):
        return (np.all(np.isfinite(x))
                and np.max(A @ x - b) <= 1.0e-7
                and abs(x[2]) <= half_height + 1.0e-7)

    # A genuinely feasible point inside the cylinder proves intersection even
    # if the optimizer did not report convergence; this is a safe early acceptance.
    if feasible_point(result.x) and radial_squared(result.x) <= (radius + GEOMETRIC_TOL_MM) ** 2:
        return True

    # If SLSQP succeeded and its minimum is feasible, we can reject an outside cell.
    if result.success and feasible_point(result.x):
        return False

    # Robust fallback: solve the same convex quadratic program with trust-constr.
    # The linear hull constraints and z slab exactly match the initial problem.
    # This fallback is invoked only for the rare cells where SLSQP fails.
    result2 = minimize(
        radial_squared, feasible.x,
        jac=radial_gradient,
        hess=lambda x: np.diag([2.0, 2.0, 0.0]),
        method="trust-constr",
        constraints=[LinearConstraint(A, -np.inf, b)],
        bounds=Bounds([-np.inf, -np.inf, -half_height],
                      [np.inf, np.inf, half_height]),
        options={"gtol": 1e-9, "xtol": 1e-10, "maxiter": 300},
    )
    # Do not substitute a centroid test or silently discard a failed cell:
    # such shortcuts would violate the whole-intersecting-element selection rule.
    if not result2.success or not feasible_point(result2.x):
        raise RuntimeError(
            "Cylinder/cell intersection optimization could not be certified. "
            f"SLSQP: {result.message}; trust-constr: {result2.message}"
        )
    return bool(radial_squared(result2.x) <= (radius + GEOMETRIC_TOL_MM) ** 2)


def select_region(mesh, center, axis, diameter, height):
    """Return 0-based indices of every cell intersecting one cylinder ROI."""
    # Convert the user-entered center into an array.
    center = np.asarray(center, dtype=float)
    # Convert region dimensions into the radius and the half-height.
    radius = diameter / 2.0
    half_height = height / 2.0
    # Reject geometrically invalid region dimensions.
    if radius <= 0 or half_height <= 0:
        raise ValueError("Cylinder diameter and height must be positive")
    # Create an orthonormal rotation basis for the cylinder.
    basis = cylinder_basis(axis)
    # Compute a conservative world-coordinate axis-aligned cylinder bounding box.
    extent = np.array([half_height * abs(basis[i, 2]) + radius * np.linalg.norm(basis[i, :2])
                       for i in range(3)])
    # Inspect only elements with a bounding box intersecting the cylinder bounding box.
    from fast_regions import candidate_cells
    candidate_ids, candidate_points, candidate_connectivity = candidate_cells(mesh, center, extent)
    # Initialize a list of selected cell indices.
    selected = []
    # Test each candidate using the convex-hull/cylinder intersection procedure.
    for cell_id in candidate_ids:
        # Obtain all nodes that define the finite element.
        node_points = (candidate_points[candidate_connectivity[cell_id]] if candidate_connectivity is not None else mesh.get_cell(cell_id).points)
        # Include every cell whose geometry overlaps the region, even slightly.
        if cylinder_intersects_cell(node_points, center, basis, radius, half_height):
            selected.append(cell_id)
    # Return an integer array suitable for NumPy and PyVista indexing.
    return np.asarray(selected, dtype=int)


def analyze_study(study_folder, configuration_file, make_plots=True):
    """Load one study, calculate eight region statistics, and export them."""
    # Identify the file containing only the fixation plate mesh and its cell stresses.
    mesh_path = study_folder / "plate_results.vtu"
    # Stop early with a useful explanation if the mesh is absent.
    if not mesh_path.is_file():
        raise FileNotFoundError(f"Missing study mesh: {mesh_path}")
    # Load the study's plate mesh, its cells and associated result fields.
    mesh = pv.read(mesh_path)
    # Enforce a single FE unstructured grid, not multiple bodies or a surface mesh.
    if not isinstance(mesh, pv.UnstructuredGrid):
        raise TypeError("plate_results.vtu must contain one unstructured 3D plate mesh")
    # Ensure equivalent stresses were exported as cell, not nodal, data.
    if STRESS_FIELD not in mesh.cell_data:
        raise KeyError(f"Missing cell field '{STRESS_FIELD}'. Found: {list(mesh.cell_data.keys())}")
    # Read a single stress value for each element.
    stresses = np.asarray(mesh.cell_data[STRESS_FIELD], dtype=float)
    # Validate that exactly one stress value is attached to every element.
    if stresses.shape != (mesh.n_cells,) or not np.all(np.isfinite(stresses)):
        raise ValueError("Stress array must contain one finite scalar for every FE cell")
    # Calculate full physical element volumes using the original plate mesh.
    volumes = np.asarray(mesh.compute_cell_sizes(length=False, area=False, volume=True)
                         .cell_data["Volume"], dtype=float)
    # Reject zero-size, negative, non-finite, or non-solid elements.
    if np.any(~np.isfinite(volumes)) or np.any(volumes <= 0):
        raise ValueError("Mesh contains non-positive/non-finite 3D element volumes")
    # Read the reusable ROI configuration, including all eight screw-hole coordinates.
    with configuration_file.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    # Confirm precisely eight holes and the required proximal-to-distal ordering.
    if not config.get("review_approved", False):
        raise ValueError("Geometry fit needs explicit review: inspect all eight axes and set review_approved=true")
    holes = config["holes"]
    if sorted(int(hole["id"]) for hole in holes) != sorted(EXPECTED_HOLE_IDS):
        raise ValueError("Configuration hole IDs must match this reconstruction exactly")
    # Create a results folder under this single study, separate from input files.
    output_folder = study_folder / "output"
    # Create the folder even when it does not already exist.
    output_folder.mkdir(exist_ok=True)
    # Start a list of output rows, one for each screw-hole region.
    rows = []
    # Preserve actual mesh-cell selections for factual figures.
    selections = {}
    # Calculate independent statistics for all eight cylinders.
    for hole in sorted(holes, key=lambda item: int(item["id"])):
        # Use per-hole settings if supplied, otherwise use shared dimensions and axis.
        diameter = float(hole.get("diameter_mm", config["default_diameter_mm"]))
        height = float(hole.get("height_mm", config["default_height_mm"]))
        axis = hole.get("axis", config["default_axis"])
        # Select all finite elements intersecting this solid cylinder.
        selected = select_region(mesh, hole["center_mm"], axis, diameter, height)
        # Raise an informative error rather than exporting an invalid average.
        if len(selected) == 0:
            raise ValueError(f"Hole {hole['id']}: no elements intersect this ROI")
        selections[int(hole["id"])] = selected
        # Extract the element values and FULL element volumes, including boundary cells.
        s = stresses[selected]
        v = volumes[selected]
        # Sum the full volumes of the selected elements, not their clipped fractions.
        region_volume = float(np.sum(v))
        # Calculate a physical full-element-volume-weighted arithmetic stress mean.
        weighted_mean = float(np.sum(s * v) / region_volume)
        # Calculate the unweighted element arithmetic mean stress.
        element_mean = float(np.mean(s))
        # Calculate the unweighted element median stress.
        element_median = float(np.median(s))
        # Calculate the requested median divided by selected FULL element volume.
        normalized = element_median / region_volume
        # Append the measurement and its inputs to the summary table.
        rows.append({"hole_id": int(hole["id"]),
                     "region": (("proximal" if int(hole["id"]) == 2 else "distal") if SETTINGS["implant_kind"] == "nail" else ("proximal" if int(hole["id"]) <= 3 else "allograft" if int(hole["id"]) <= 5 else "distal")),
                     "diameter_mm": diameter, "height_mm": height,
                     "number_of_elements": len(selected),
                     "selected_element_volume_mm3": region_volume,
                     "geometric_cylinder_volume_mm3": float(np.pi * (diameter / 2.0) ** 2 * height),
                     "volume_weighted_mean_MPa": weighted_mean,
                     "element_mean_MPa": element_mean,
                     "element_median_MPa": element_median,
                     "volume_weighted_median_MPa":volume_weighted_median(s,v),
                     "median_per_volume_MPa_per_mm3": normalized,
                     "weighted_mean_per_volume_MPa_per_mm3": weighted_mean / region_volume,
                     "element_mean_per_volume_MPa_per_mm3": element_mean / region_volume})
        # Export IDs of selected cells for auditing and optional visualization.
        selected_mesh = mesh.extract_cells(selected)
        # Save a cell-subset VTU that can be inspected in ParaView or PyVista.
        selected_mesh.save(output_folder / f"hole_{int(hole['id']):02d}_selected.vtu")
        # Report progress and element counts to the VS Code terminal.
        print(f"Hole {int(hole['id'])}: {len(selected)} cells, "
              f"volume={region_volume:.3f} mm^3, weighted mean={weighted_mean:.3f} MPa")
    # Name the summary consistently for downstream comparisons between studies.
    summary_path = output_folder / "hole_stress_summary.csv"
    # Create the CSV file with Excel-compatible UTF-8 encoding.
    with summary_path.open("w", newline="", encoding="utf-8-sig") as stream:
        # Get column names from the first computed result.
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        # Write the column header.
        writer.writeheader()
        # Write one row for each of the eight screw-hole ROIs.
        writer.writerows(rows)
    # Inform the operator where the CSV was saved.
    print(f"\nSaved: {summary_path}")
    if make_plots:
        from plot_plate import generate_figures
        generate_figures(mesh, sorted(holes, key=lambda h: int(h["id"])),
                         config, selections, rows, output_folder)


# Execute only when called as a Python script rather than imported as a module.
if __name__ == "__main__":
    # Create a command-line parser for the one-study-at-a-time workflow.
    parser = argparse.ArgumentParser(description="Analyze eight plate screw-hole stress ROIs")
    # Require the folder for the single study to process.
    parser.add_argument("--study", type=Path, required=True, help="Folder containing plate_results.vtu")
    # Allow a shared hole coordinate/configuration file for all studies.
    parser.add_argument("--config", type=Path, default=Path("config/holes.json"))
    parser.add_argument("--no-plots", action="store_true", help="Skip PNG figures")
    # Read command-line options supplied by the VS Code terminal.
    args = parser.parse_args()
    # Run the study analysis using the requested study and config paths.
    analyze_study(args.study, args.config, make_plots=not args.no_plots)
