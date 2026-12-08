"""Additional host–graft interface micromotion analysis (v7 only).

This script reads each original ANSYS RST without running MAPDL or changing
any v6 stress calculation. The source-level ideas are specifically adapted
from Subbu's ``interface_metrics.py``, ``metric_math.py`` and ``robust_nsl.py``.

Micromotion is the displacement INCREMENT from the user-defined unloaded initial state t=0
up to the final 10 Nm torsion state t=3. It is computed between paired host
and graft material points on quadratic CONTA174 surfaces, *not* by nearest
mesh-node matching or by interpreting ANSYS SLIDE/GAP contact variables.
"""
from __future__ import annotations

from model_runtime import (SETTINGS, CASES, SIZES, ROLES, BODY_REFS, BONE_REFS, BODY_LABELS, PROXIMAL_REF, DISTAL_REF, GRAFT_REF, IMPLANT_REF, EXPECTED_HOLE_IDS, INTERFACE_PAIRS, SELECTED_CONTACT_IDS, LOAD_DESCRIPTION, selected_contact_ids, state_time, refinement_text)

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ansys.mapdl import reader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pyvista as pv
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm, Normalize

from interface_pairing import canonical_tri6, plane_fit, OpposingSurface, paired_increment
from initial_reference import load_translations
from stage_timing import timed


plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 11, 'axes.titlesize': 12,
    'axes.labelsize': 11, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'figure.titlesize': 14, 'savefig.dpi': 300,
})

# These physical-side real-constant IDs and body references were recovered by
# Subbu for the user's original transverse plate model. They are VALIDATED
# against actual body connectivity in each RST, not assumed correct silently.
DEFAULT_INTERFACE_PAIRS = INTERFACE_PAIRS


def as_json(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: as_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [as_json(v) for v in obj]
    return obj


def select_time(rst, target, model):
    """Use physical times, since refinements may save different substeps."""
    if target==0 and SETTINGS.get('reference_state')=='initial_unloaded':return -1
    times = np.asarray(rst.time_values, float)
    found = np.flatnonzero(np.isclose(times, target, rtol=0, atol=1e-6))
    if not len(found):
        raise ValueError(f'{model}: required result time {target:g} is missing; '
                         f'available times are {times.tolist()}')
    return int(found[-1])


def lookup(sorted_ids, data, requested):
    """Exact original ANSYS node-ID lookup; never interpolate by row number."""
    req = np.asarray(requested, dtype=np.int64)
    j = np.searchsorted(sorted_ids, req)
    if np.any(j >= len(sorted_ids)) or not np.array_equal(sorted_ids[j], req):
        raise ValueError('Requested contact node absent from RST displacement/coordinate table')
    return np.asarray(data)[j]


def body_node_lists(mesh, offsets):
    """Collect node membership and body centroids for host and graft solids."""
    reference = np.asarray(mesh._elem[offsets + 1], dtype=np.int64)
    element_types = np.asarray(mesh.etype, dtype=np.int64)
    answer = {}
    for number in BONE_REFS:
        indexes = np.flatnonzero((reference == number) & (element_types == 187))
        if not len(indexes):
            raise ValueError(f'Missing SOLID187 body reference {number}; verify proximal host, distal host and graft IDs')
        # The v6 exporter uses the same SOLID187 10-node connectivity convention.
        conn = mesh._elem[offsets[indexes, None] + np.arange(10, 20)].reshape(-1)
        nodes = np.unique(conn)
        xyz = lookup(mesh.nnum, mesh.nodes, nodes)
        answer[number] = {
            'nodes': nodes,
            'centroid': np.mean(xyz, axis=0),
            'solid_element_count': int(len(indexes)),
        }
    return answer


def contact_surface(mesh, offsets, real_id, bodies, length_factor):
    """Read one actual 6-node ANSYS CONTA174 surface and identify its bone body."""
    ids = np.flatnonzero((np.asarray(mesh.etype) == 174) &
                         (np.asarray(mesh.elem_real_constant) == real_id))
    triangles = []
    elem_ids = []
    for j in ids:
        record = mesh._elem[offsets[j]:mesh._elem_off[j + 1]]
        faces = canonical_tri6(record[10:])
        triangles.append(faces)
        elem_ids.append(int(record[8]))
    if not len(triangles):
        raise ValueError(f'Missing CONTA174 real-constant side {real_id}; '
                         'check host–graft contact pair IDs in your model')
    triangles = np.asarray(triangles, dtype=np.int64)
    unique_ids = np.unique(triangles)
    memberships = {k: int(np.isin(unique_ids, body['nodes']).sum()) for k, body in bodies.items()}
    body_id = max(memberships, key=memberships.get)
    if memberships[body_id] != len(unique_ids):
        raise ValueError(f'Contact surface {real_id} cannot be assigned to exactly one bone body: {memberships}')
    return {
        'real_id': int(real_id),
        'body_ref': int(body_id),
        'node_ids': unique_ids,
        'tri_nodes': triangles,
        'element_ids': np.asarray(elem_ids, dtype=np.int64),
        'coords_mm': lookup(mesh.nnum, mesh.nodes, unique_ids) * length_factor,
        'tri_coords_mm': lookup(mesh.nnum, mesh.nodes, triangles) * length_factor,
        'overlaps': memberships,
    }


def scatter_data_planar(model, name, host, graft, bodies, nnum_pre, u_pre,
                 nnum_end, u_end, *, coverage_min=0.90):
    """Project original host surface nodes onto opposite quadratic graft faces.

    Sample every original host surface node, avoiding duplicated per-face nodes;
    the target graft displacement is interpolated at the projected point.
    """
    host_ref = host['body_ref']
    graft_ref = graft['body_ref']
    direction = (bodies[graft_ref]['centroid'] - bodies[host_ref]['centroid'])
    plane_center, normal, basis, fit = plane_fit(
        np.vstack([host['coords_mm'], graft['coords_mm']]), direction
    )
    graft_surface = OpposingSurface(graft['tri_coords_mm'], graft['element_ids'], plane_center, basis)
    target, N, residual = graft_surface.pair(host['coords_mm'])
    accepted = target >= 0
    coverage = float(accepted.mean())
    if not np.any(accepted):
        raise ValueError(f'{model} {name}: no host nodes project onto the opposite graft surface')
    if coverage < 0.5:
        raise ValueError(f'{model} {name}: projected node coverage {coverage:.1%} <50%; '
                         'check contact definitions, geometry and pairing before interpreting micromotion')
    if coverage < coverage_min:
        print(f'WARNING: {model} {name} paired-node coverage is {coverage:.1%}, '
              f'below the requested {coverage_min:.0%}; extrema are for paired nodes only.', flush=True)

    xa = host['coords_mm'][accepted]
    host_ids = host['node_ids'][accepted]
    target_tri_ids = graft_surface.element_ids[target[accepted]]
    target_faces = graft['tri_nodes'][target[accepted]]
    weights = N[accepted]
    xb = np.einsum('ni,nij->nj', weights, graft['tri_coords_mm'][target[accepted]])
    up_a = lookup(nnum_pre, u_pre, host_ids)
    up_b = np.einsum('ni,nij->nj', weights, lookup(nnum_pre, u_pre, target_faces))
    ue_a = lookup(nnum_end, u_end, host_ids)
    ue_b = np.einsum('ni,nij->nj', weights, lookup(nnum_end, u_end, target_faces))
    motion = paired_increment(xa, xb, up_a, up_b, ue_a, ue_b, normal.copy())
    normal_motion = motion['normal_increment_mm']
    tangent_motion = motion['tangential_increment_mm']
    imax_signed = int(np.argmax(normal_motion))
    imax_shear = int(np.argmax(tangent_motion))
    max_open = max(0.0, float(normal_motion[imax_signed]))
    local = (xa - plane_center) @ basis
    target_local = (graft['coords_mm'] - plane_center) @ basis

    quality_flags = []
    if coverage < coverage_min:
        quality_flags.append('LOW_PROJECTION_COVERAGE')
    if float(np.max(motion['reference_projected_mismatch_mm'])) > 1e-5:
        quality_flags.append('UNEXPECTED_IN_PLANE_PAIRING_RESIDUAL')
    if fit['plane_rms_mm'] > 0.5:
        quality_flags.append('NONPLANAR_COMMON_INTERFACE_CHECK_REFERENCE_NORMAL')
    if np.max(np.abs(normal_motion)) > .5 or np.max(tangent_motion) > .5:
        quality_flags.append('INCREMENT_OVER_0P5MM_CHECK_DEFORMATION_AND_UNITS')
    if np.max(np.abs(motion['reference_gap_mm'])) > 1.0:
        quality_flags.append('REFERENCE_GAP_OVER_1MM_CHECK_OPPOSING_SURFACE_MATCH')

    return {
        'model': model, 'junction': name, 'host': host, 'graft': graft,
        'host_node_ids': host_ids, 'target_face_element_ids': target_tri_ids,
        'source_xyz_mm': xa, 'target_xyz_mm': xb,
        'host_uv_mm': local, 'graft_uv_mm': target_local,
        'normal_mm': normal_motion, 'tangent_mm': tangent_motion,
        'initial_signed_gap_mm': motion['reference_gap_mm'],
        'projected_mismatch_mm': motion['reference_projected_mismatch_mm'],
        'pairing_residual_mm': residual[accepted],
        'coverage': coverage, 'requested_host_nodes': int(len(host['node_ids'])),
        'accepted_host_nodes': int(len(host_ids)),
        'max_normal_opening_mm': max_open,
        'max_signed_normal_increment_mm': float(normal_motion[imax_signed]),
        'min_signed_normal_increment_mm': float(np.min(normal_motion)),
        'max_tangential_increment_mm': float(tangent_motion[imax_shear]),
        'max_opening_node_id': int(host_ids[imax_signed]) if max_open > 0 else None,
        'max_tangent_node_id': int(host_ids[imax_shear]),
        'normal_host_to_graft': normal,
        'plane_fit': fit, 'quality_flags': quality_flags,
    }


def _tri_edges(face_coordinates, plane_center, basis):
    """Create XY line segments of actual 6-node contact faces for geometry review."""
    projected = (face_coordinates - plane_center) @ basis
    segments = []
    for points in projected:
        for a, middle, b in ((0, 3, 1), (1, 4, 2), (2, 5, 0)):
            segments.append(points[[a, middle]])
            segments.append(points[[middle, b]])
    return np.asarray(segments, float)




def _build_quadratic_tet_grid(mesh, offsets, element_indices, length_factor):
    """Build a PyVista quadratic-tetra grid from selected SOLID187 elements."""
    element_indices = np.asarray(element_indices, dtype=np.int64)
    if len(element_indices) == 0:
        return None
    connectivity = np.empty((len(element_indices), 10), dtype=np.int64)
    for start in range(0, len(element_indices), 10000):
        chunk = element_indices[start:start + 10000]
        connectivity[start:start + len(chunk)] = mesh._elem[offsets[chunk, None] + np.arange(10, 20)]
    unique_nodes, inverse = np.unique(connectivity, return_inverse=True)
    points = lookup(mesh.nnum, mesh.nodes, unique_nodes) * length_factor
    cells = np.column_stack([
        np.full(len(element_indices), 10, dtype=np.int64),
        inverse.reshape(-1, 10),
    ]).ravel()
    types = np.full(len(element_indices), pv.CellType.QUADRATIC_TETRA, dtype=np.uint8)
    return pv.UnstructuredGrid(cells, types, points)


def _build_interface_face_grid(surface):
    """Build quadratic triangular contact-face patches from one surface side."""
    tri = np.asarray(surface['tri_coords_mm'], float)
    points = tri.reshape(-1, 3)
    count = len(tri)
    cells = np.column_stack([
        np.full(count, 6, dtype=np.int64),
        np.arange(count * 6, dtype=np.int64).reshape(count, 6),
    ]).ravel()
    types = np.full(count, pv.CellType.QUADRATIC_TRIANGLE, dtype=np.uint8)
    return pv.UnstructuredGrid(cells, types, points)


def draw_full_model_overview(model, mesh, offsets, bodies, plate_ref, interfaces, outdir, length_factor):
    """Create an isometric full-model figure showing the two investigated interfaces.

    The geometry is derived directly from the original ANSYS mesh. Host bones,
    allograft, plate and screws are shown semi-transparent. The proximal and distal
    contact interfaces are highlighted and annotated with leaders placed to the
    side of the model so they do not cover relevant geometry details.
    """
    solids = np.asarray(mesh.etype, dtype=np.int64) == 187
    refs = np.asarray(mesh._elem[offsets + 1], dtype=np.int64)
    host_prox = np.flatnonzero(solids & (refs == PROXIMAL_REF))
    host_dist = np.flatnonzero(solids & (refs == DISTAL_REF))
    graft = np.flatnonzero(solids & (refs == GRAFT_REF))
    plate = np.flatnonzero(solids & (refs == int(plate_ref)))
    screws = np.flatnonzero(solids & ~np.isin(refs, [*BONE_REFS, int(plate_ref)]))

    parts = {
        'Proximal host bone': (_build_quadratic_tet_grid(mesh, offsets, host_prox, length_factor), '#d9d9d9', 0.24),
        'Distal host bone': (_build_quadratic_tet_grid(mesh, offsets, host_dist, length_factor), '#cfcfcf', 0.24),
        'Allograft': (_build_quadratic_tet_grid(mesh, offsets, graft, length_factor), '#f1c27d', 0.26),
        'Nail': (_build_quadratic_tet_grid(mesh, offsets, plate, length_factor), '#7da7d9', 0.34),
        'Screws': (_build_quadratic_tet_grid(mesh, offsets, screws, length_factor), '#a8a8e6', 0.22),
    }
    proximal_patch = _build_interface_face_grid(interfaces['proximal']['host'])
    distal_patch = _build_interface_face_grid(interfaces['distal']['host'])
    outdir.mkdir(parents=True, exist_ok=True)
    pv.global_theme.font.family = 'arial'
    pv.global_theme.font.size = 14
    plotter = pv.Plotter(off_screen=True, window_size=(1700, 1300))
    plotter.set_background('white')
    for _name, (grid, color, opacity) in parts.items():
        if grid is not None:
            plotter.add_mesh(grid, color=color, opacity=opacity, show_edges=False, smooth_shading=False)
    plotter.add_mesh(proximal_patch, color='#d94801', opacity=1.0, show_edges=True, line_width=0.8)
    plotter.add_mesh(distal_patch, color='#2b8cbe', opacity=1.0, show_edges=True, line_width=0.8)
    plotter.add_axes()
    plotter.add_text(f'Model {model} | Full-model overview of the two micromotion interfaces',
                     position='upper_left', font='arial', font_size=16, color='black')

    all_points = [grid.points for grid, _, _ in parts.values() if grid is not None]
    if all_points:
        full_points = np.vstack(all_points)
        bounds = np.array([full_points[:,0].min(), full_points[:,0].max(),
                           full_points[:,1].min(), full_points[:,1].max(),
                           full_points[:,2].min(), full_points[:,2].max()])
    else:
        bounds = np.array(mesh.nodes.min(axis=0).tolist() + mesh.nodes.max(axis=0).tolist()) * length_factor
    center = np.array([(bounds[0]+bounds[1])/2, (bounds[2]+bounds[3])/2, (bounds[4]+bounds[5])/2], float)
    span_y = max(bounds[3]-bounds[2], 1.0)
    span_z = max(bounds[5]-bounds[4], 1.0)
    label_x = bounds[1] + 0.18 * max(bounds[1]-bounds[0], 1.0)
    label_positions = {
        'proximal': np.array([label_x, center[1] + 0.20 * span_y, center[2] + 0.20 * span_z]),
        'distal': np.array([label_x, center[1] - 0.20 * span_y, center[2] - 0.18 * span_z]),
    }
    patch_centroids = {
        'proximal': np.asarray(proximal_patch.cell_centers().points).mean(axis=0),
        'distal': np.asarray(distal_patch.cell_centers().points).mean(axis=0),
    }
    colors = {'proximal': '#d94801', 'distal': '#2b8cbe'}
    texts = {'proximal': 'Proximal interface', 'distal': 'Distal interface'}
    for key in ('proximal', 'distal'):
        origin = patch_centroids[key]
        label = label_positions[key]
        plotter.add_lines(np.vstack([origin, label]), color=colors[key], width=2.0)
        plotter.add_point_labels(label[None, :], [texts[key]], show_points=False,
                                 font_family='arial', font_size=18,
                                 text_color=colors[key], always_visible=True)
    plotter.view_isometric()
    plotter.reset_camera()
    plotter.screenshot(str(outdir / 'full_model_interface_overview.png'))
    plotter.close()

def draw_maps(model, data, outdir):
    """Two separate figures per model, each with proximal + distal panels.

    Scattered points are the actual host surface nodes (accepted projections).
    Color is the interpolated relative displacement increment, in mm.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    for key, title, filename in (
        ('normal_mm', 'Normal opening increment', 'normal_opening_increment.png'),
        ('tangent_mm', 'Tangential displacement increment', 'tangential_displacement_increment.png'),
    ):
        values = np.hstack([data[name][key] for name in ('proximal', 'distal')])
        if key == 'normal_mm':
            maximum = max(float(np.max(np.abs(values))), 1e-12)
            norm = TwoSlopeNorm(vmin=-maximum, vcenter=0, vmax=maximum)
            cmap = 'coolwarm'
        else:
            norm = Normalize(vmin=0, vmax=max(float(np.max(values)), 1e-12))
            cmap = 'viridis'
        fig, axs = plt.subplots(1, 2, figsize=(12.6, 5.8), constrained_layout=True)
        for ax, name in zip(axs, ('proximal', 'distal')):
            d = data[name]
            uv = d['host_uv_mm']
            sc = ax.scatter(uv[:, 0], uv[:, 1], c=d[key], s=18, linewidths=0,
                            cmap=cmap, norm=norm, rasterized=True)
            index = int(np.argmax(d[key]))
            ax.scatter([uv[index, 0]], [uv[index, 1]], facecolors='none',
                       edgecolors='black', s=60, linewidths=1.0, zorder=4)
            maximum = (d['max_normal_opening_mm'] if key == 'normal_mm' else d['max_tangential_increment_mm'])
            ax.set_title(f'{name.capitalize()} junction\n'
                         f'max = {maximum:.4f} mm  | paired {d["coverage"]:.1%}')
            ax.set_xlabel('Local interface x (mm)')
            ax.set_ylabel('Local interface y (mm)')
            ax.set_aspect('equal', adjustable='box')
            ax.grid(alpha=.12)
        fig.colorbar(sc, ax=axs, label=f'{title} (mm)', fraction=0.035, pad=0.025)
        fig.suptitle(f'Model {model} | {title}')
        fig.savefig(outdir / filename, dpi=300)
        plt.close(fig)

    # Third figure: physical host and graft surfaces in the same plane projection.
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 5.8), constrained_layout=True)
    for ax, name in zip(axs, ('proximal', 'distal')):
        d = data[name]
        a, b = d['host_uv_mm'], d['graft_uv_mm']
        ax.scatter(a[:, 0], a[:, 1], s=12, label='Host surface nodes', alpha=.75)
        ax.scatter(b[:, 0], b[:, 1], s=12, label='Graft surface nodes', alpha=.65)
        ax.set_title(f'{name.capitalize()} host–graft interface | model {model}')
        ax.set_xlabel('Local interface x (mm)')
        ax.set_ylabel('Local interface y (mm)')
        ax.set_aspect('equal', adjustable='box')
        ax.grid(alpha=.12)
        ax.legend(loc='best', fontsize=9)
    fig.suptitle(f'Original ANSYS quadratic contact-surface node projection | model {model}')
    fig.savefig(outdir / 'interface_geometry.png', dpi=300)
    plt.close(fig)


def write_samples(outdir, data):
    """Store auditable pointwise data, including rejected projection counts."""
    for name in ('proximal', 'distal'):
        d = data[name]
        p = outdir / f'{name}_host_projection_micromotion.csv'
        with p.open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow([
                'host_node_id', 'paired_graft_face_element_id',
                'host_x_mm', 'host_y_mm', 'host_z_mm',
                'local_u_mm', 'local_v_mm',
                'signed_normal_increment_mm', 'tangential_increment_magnitude_mm',
                'initial_signed_gap_mm', 'in_plane_projection_mismatch_mm',
                'quadratic_projection_residual_mm',
            ])
            for i, node in enumerate(d['host_node_ids']):
                writer.writerow([
                    int(node), int(d['target_face_element_ids'][i]),
                    *map(float, d['source_xyz_mm'][i]),
                    *map(float, d['host_uv_mm'][i]),
                    float(d['normal_mm'][i]), float(d['tangent_mm'][i]),
                    float(d['initial_signed_gap_mm'][i]),
                    float(d['projected_mismatch_mm'][i]),
                    float(d['pairing_residual_mm'][i]),
                ])


def run(studies, *, preload_time=2.0, final_time=3.0, min_coverage=.90):
    """Evaluate host/graft micromotion for all four RSTs; v6 outputs untouched.

    Called only after the v6 computations finish. RST and solver input files
    remain read-only. Output is isolated under output/interface_micromotion.
    """
    studies = Path(studies)
    global_out = studies / 'interface_micromotion'
    global_out.mkdir(parents=True, exist_ok=True)
    combined_path = global_out / 'micromotion_summary.csv'
    for previous in global_out.glob('*.png'):
        previous.unlink()
    combined_path.unlink(missing_ok=True)  # Do not retain a stale comparison after failure.
    rows = []
    # Clear outputs for *all* four models before any recalculation. This avoids
    # presenting a previous run's PNGs/CSVs after a partial failure.
    for case in CASES:
        location = studies / case / 'output' / 'interface_micromotion'
        if location.exists():
            for extension in ('*.png', '*.csv', '*.json'):
                for previous in location.glob(extension):
                    previous.unlink()
    for model in CASES:
        root = studies / model
        rstpath = root / 'file.rst'
        meta = root / 'plate_results.metadata.json'
        if not rstpath.is_file():
            raise FileNotFoundError(f'Missing {rstpath}')
        if not meta.is_file():
            raise FileNotFoundError(f'Missing {meta}; run the v6 exporter first')
        metadata = json.loads(meta.read_text(encoding='utf-8'))
        lu = metadata['input_length_unit']
        if lu not in ('m', 'mm'):
            raise ValueError(f'{model}: unknown RST length unit {lu!r}')
        factor = 1000.0 if lu == 'm' else 1.0
        output = root / 'output' / 'interface_micromotion'
        output.mkdir(parents=True, exist_ok=True)
        # Remove old v7-only artifacts before generating fresh ones.
        for pattern in ('*.png', '*.csv', '*.json'):
            for old in output.glob(pattern):
                old.unlink()
        print(f'v8 micromotion: reading {model} RST and host/graft contact surfaces ...', flush=True)
        rst = reader.read_binary(rstpath, read_mesh=True, parse_vtk=False, flag_vtk_parse=False)
        if rst.grid is not None:
            raise RuntimeError('Unexpected full-model VTK allocation')
        idx0, idx1 = select_time(rst, preload_time, model), select_time(rst, final_time, model)
        if idx0 >= idx1:
            raise ValueError(f'{model}: preload time must precede final time')
        mesh = rst.mesh
        if np.any(np.diff(mesh.nnum) <= 0):
            raise ValueError(f'{model}: mesh node IDs are not sorted ascending')
        offsets = mesh._elem_off[:-1]
        bodies = body_node_lists(mesh, offsets)
        surfaces = {}
        for pair in DEFAULT_INTERFACE_PAIRS.values():
            for rc in pair['real_constant_ids']:
                surfaces[rc] = contact_surface(mesh, offsets, rc, bodies, factor)
        # Read/validate only the host and graft surface nodes used by the
        # micromotion calculation. Other RST nodes may contain undefined DOFs.
        required_contact_nodes = np.unique(np.concatenate([
            surface['node_ids'] for surface in surfaces.values()
        ]))
        n0, u0, decoder0 = load_translations(
            rst, idx0, factor, required_nodes=required_contact_nodes
        )
        n1, u1, decoder1 = load_translations(
            rst, idx1, factor, required_nodes=required_contact_nodes
        )
        interfaces = {}
        for name, pair in DEFAULT_INTERFACE_PAIRS.items():
            ss = [surfaces[k] for k in pair['real_constant_ids']]
            host = [s for s in ss if s['body_ref'] == pair['host_body_ref']]
            graft = [s for s in ss if s['body_ref'] == pair['graft_body_ref']]
            if len(host) != 1 or len(graft) != 1:
                raise ValueError(f'{model} {name}: contact real constants {pair["real_constant_ids"]} '
                                 'do not identify exactly one host and graft side; '
                                 'verify actual CONTA174 real constants and body references')
            interfaces[name] = timed(f'{model}: {name} micromotion pairing', scatter_data, model, name, host[0], graft[0], bodies,
                                             n0, u0, n1, u1, coverage_min=min_coverage)
            d = interfaces[name]
            print(f'  {name}: max opening={d["max_normal_opening_mm"]:.6g} mm; '
                  f'max tangent={d["max_tangential_increment_mm"]:.6g} mm; '
                  f'coverage={d["coverage"]:.1%}', flush=True)
            for flag in d['quality_flags']:
                print(f'  WARNING {model} {name}: {flag}', flush=True)
            rows.append({
                'model': model, 'junction': name,
                'expected_applied_torsion_Nm': SETTINGS['applied_torque_Nm'],
                'applied_torsion_verification': 'USER-SPECIFIED: confirm ANSYS load history; RST time alone does not prove 10 Nm',
                'preload_result_index_zero_based': idx0,
                'preload_time': preload_time,
                'full_result_index_zero_based': idx1,
                'full_time': final_time,
                'host_body_type_reference': pair['host_body_ref'],
                'graft_body_type_reference': pair['graft_body_ref'],
                'host_contact_real_constant': host[0]['real_id'],
                'graft_contact_real_constant': graft[0]['real_id'],
                'requested_host_nodes': d['requested_host_nodes'],
                'accepted_paired_host_nodes': d['accepted_host_nodes'],
                'coverage_fraction': d['coverage'],
                'max_normal_opening_increment_mm': d['max_normal_opening_mm'],
                'max_signed_normal_increment_mm': d['max_signed_normal_increment_mm'],
                'min_signed_normal_increment_mm': d['min_signed_normal_increment_mm'],
                'max_tangential_displacement_increment_mm': d['max_tangential_increment_mm'],
                'node_id_of_max_opening': d['max_opening_node_id'],
                'node_id_of_max_tangent': d['max_tangent_node_id'],
                'input_length_unit': lu,
                'quality_flags': ';'.join(d['quality_flags']),
                'result_status': 'EXTRACTED; NOT YET INDEPENDENTLY VALIDATED AGAINST ANSYS',
            })
        for junction, data in interfaces.items():
            if 'local_reference_normals' in data:
                np.savetxt(output / f'{junction}_local_reference_normals.csv', np.column_stack([data['host_node_ids'], data['local_reference_normals']]), delimiter=',', header='node_id,nx,ny,nz', comments='')
        draw_maps(model, interfaces, output)
        plate_ref = metadata['plate_element_type_ref']
        draw_full_model_overview(model, mesh, offsets, bodies, plate_ref, interfaces, output, factor)
        write_samples(output, interfaces)
        from publication_views import write_micromotion_views
        write_micromotion_views(model, interfaces, output, SETTINGS)
        report = {
            'model': model,
            'preload_time': preload_time,
            'final_time': final_time,
            'rst_preload_set_index_zero_based': idx0,
            'rst_final_set_index_zero_based': idx1,
            'length_conversion_to_mm': factor,
            'displacement_decoder_preload': decoder0,
            'displacement_decoder_final': decoder1,
            'source': str(rstpath),
            'method': ('Quadratic 3D closest opposing-surface pairing; fixed local reference normals' if SETTINGS['osteotomy']=='dovetail' else 'v13 quadratic planar projection; fixed reference normal'),
            'surface_source': 'Original CONTA174 faces; contact real constants and body membership checked for this model',
            'figures': ['interface_geometry.png','normal_opening_increment.png','tangential_displacement_increment.png','full_model_interface_overview.png'],
            'interfaces': {name: {
                'host_real_id': d['host']['real_id'],
                'graft_real_id': d['graft']['real_id'],
                'normal_host_to_graft': d['normal_host_to_graft'],
                'plane_fit_mm': d['plane_fit'],
                'coverage_fraction': d['coverage'],
                'max_normal_opening_increment_mm': d['max_normal_opening_mm'],
                'max_tangential_displacement_increment_mm': d['max_tangential_increment_mm'],
                'flags': d['quality_flags'],
            } for name, d in interfaces.items()},
            'caveats': [
                'Increments are between saved displacement states; not cumulative ANSYS frictional SLIDE or contact GAP',
                'Normal direction fixed in reference geometry; small-motion linearized measure',
                'Point maxima use accepted host nodes only; incomplete projection coverage can miss extrema',
                'Real torque at t=3 must be checked from each ds.dat or Mechanical load history',
                'No external independent validation against Mechanical paired interface outputs has been performed',
            ],
        }
        (output / 'micromotion_quality_and_methods.json').write_text(json.dumps(as_json(report), indent=2), encoding='utf8')
        del rst
    # Save one eight-row summary with both junctions in all four models.
    with combined_path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Additional cross-model comparison of the eight requested maxima.
    # Results remain in their own v7 folder; no v6 figure is overwritten.
    x = np.arange(len(CASES))
    width = .36
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3), constrained_layout=True)
    for ax, column, label in (
        (axes[0], 'max_normal_opening_increment_mm', 'Maximum normal opening increment (mm)'),
        (axes[1], 'max_tangential_displacement_increment_mm', 'Maximum tangential increment (mm)'),
    ):
        for offset, junction in ((-width/2, 'proximal'), (width/2, 'distal')):
            values = [float(next(r[column] for r in rows
                                 if r['model'] == model and r['junction'] == junction))
                      for model in CASES]
            ax.bar(x + offset, values, width=width, label=junction.capitalize())
        ax.set_xticks(x, list(CASES))
        ax.set_xlabel('Mesh refinement model')
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(axis='y', alpha=.2)
        ax.legend()
    fig.suptitle(f'Host–graft interface micromotion maxima | unloaded initial reference to {LOAD_DESCRIPTION}')
    fig.savefig(global_out / 'maxima_by_model.png', dpi=300)
    plt.close(fig)
    print(f'v8 micromotion summary: {combined_path}', flush=True)
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--studies', default='load_cases/torsion/studies')
    p.add_argument('--preload-time', type=float, default=2.0)
    p.add_argument('--final-time', type=float, default=3.0)
    p.add_argument('--min-coverage', type=float, default=.9)
    a = p.parse_args()
    run(a.studies, preload_time=a.preload_time, final_time=a.final_time,
        min_coverage=a.min_coverage)


def scatter_data(*args, **kwargs):
    if SETTINGS["osteotomy"] == "dovetail":
        from surface_pairing import scatter_data_surface
        return scatter_data_surface(*args, **kwargs, max_gap_mm=SETTINGS.get("pairing_max_gap_mm", 1.0))
    return scatter_data_planar(*args, **kwargs)
