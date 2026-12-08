"""Fact-based renders from the ACTUAL imported FE mesh and calculated cylinder ROIs.

This module never generates hypothetical plate geometry. PyVista builds its
surfaces from the nodes/elements in the exported plate_results.vtu file.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Arial font for matplotlib graphs.
plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
})

# Use Arial-like font settings inside PyVista/VTK as well.
pv.global_theme.font.family = 'arial'
pv.global_theme.font.size = 14

# Larger, easier-to-read scalar bar.
from figure_style import settings,stress_cmap
BAR_ARGS = {
    'above_label': f"Over {settings()['stress_max_MPa']:g}",
    'title': 'von Mises (MPa)',
    'vertical': True,
    'position_x': 0.89,
    'position_y': 0.13,
    'height': 0.72,
    'width': 0.06,
    'title_font_size': 18,
    'label_font_size': 15,
    'fmt': '%.1f',
}


def make_cylinder(hole, config):
    """Build the configured cylinder ROI for one screw hole."""
    axis = np.asarray(hole.get('axis', config['default_axis']), dtype=float)
    axis /= np.linalg.norm(axis)
    diameter = float(hole.get('diameter_mm', config['default_diameter_mm']))
    height = float(hole.get('height_mm', config['default_height_mm']))
    return pv.Cylinder(center=hole['center_mm'], direction=axis,
                       radius=diameter / 2.0, height=height,
                       resolution=96, capping=True)


def stress_limits(mesh):
    """One display range for every model; original stress arrays are unchanged."""
    from figure_style import settings
    return (0.,settings()['stress_max_MPa'])


def save_render(plotter, output):
    """Apply a standard isometric camera and save a PNG."""
    plotter.view_isometric()
    plotter.reset_camera()
    plotter.screenshot(str(output))
    plotter.close()


def yz_camera(mesh, sign):
    """Camera normal to the YZ plane viewed from ±X."""
    center = np.asarray(mesh.center, float)
    distance = max(mesh.length * 2.5, 100.0)
    return [(center[0] + sign * distance, center[1], center[2]), tuple(center), (0, 0, 1)]


def add_peak_annotation(plotter, mesh, stress, sign):
    """Mark the element with the largest von Mises stress using a small unobtrusive marker."""
    idx = int(np.argmax(stress))
    point = np.asarray(mesh.cell_centers().points[idx], float)
    mag = float(stress[idx])
    label = point.copy()
    label[1] = mesh.bounds[3] + max(9.0, (mesh.bounds[3] - mesh.bounds[2]) * 0.43)
    plotter.add_mesh(pv.Sphere(radius=max(mesh.length * 0.006, 0.7), center=point), color='magenta')
    plotter.add_lines(np.array([point, label]), color='magenta', width=1.4)
    plotter.add_point_labels(np.array([label]), [f'Peak = {mag:.2f} MPa'],
                             font_family='arial', font_size=16, point_size=0,
                             shape=None, text_color='magenta', always_visible=True)


def bar_chart(labels, values, title, ylabel, output, annotations=None):
    """Create a readable bar chart with optional per-bar annotations."""
    fig, ax = plt.subplots(figsize=(10.4, 5.7))
    bars = ax.bar(labels, values)
    ax.set_xlabel('Screw hole (proximal → distal)')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis='y', alpha=0.25)
    ax.margins(y=0.20)
    if annotations is not None:
        for i, txt in enumerate(annotations):
            ax.annotate(txt, (i, values[i]), xytext=(0, 5), textcoords='offset points',
                        ha='center', fontsize=8)
    for rect, val in zip(bars, values):
        ax.annotate(f'{val:.1f}',
                    (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                    xytext=(0, 3), textcoords='offset points', ha='center', fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def generate_figures(mesh, holes, config, selections, rows, folder):
    """Generate factual figures directly from the actual exported FE mesh."""
    folder = Path(folder) / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    centers = np.array([h['center_mm'] for h in holes], dtype=float)
    stress = np.asarray(mesh.cell_data['von_mises_MPa'], float)

    # 01: actual plate geometry with hole numbering.
    p = pv.Plotter(off_screen=True, window_size=(1500, 1100))
    p.set_background('white')
    p.add_mesh(mesh, color='lightsteelblue', show_edges=False, opacity=0.9)
    p.add_point_labels(centers, [f'Hole {int(h["id"])}' for h in holes],
                       font_family='arial', font_size=20, text_color='black', point_size=10,
                       shape_opacity=0.45, always_visible=True)
    p.add_axes()
    p.add_text('Actual fixation-plate geometry with screw-hole numbering', font='arial',
               position='upper_left', font_size=16, color='black')
    save_render(p, folder / '01_plate_hole_numbers.png')

    # 02: actual plate + all cylinders.
    p = pv.Plotter(off_screen=True, window_size=(1500, 1100))
    p.set_background('white')
    p.add_mesh(mesh, color='lightgray', opacity=0.55)
    for hole in holes:
        p.add_mesh(make_cylinder(hole, config), color='orange', opacity=0.25)
    p.add_point_labels(centers, [str(h['id']) for h in holes],
                       font_family='arial', font_size=18, text_color='black', point_size=10)
    p.add_axes()
    p.add_text('Approved cylindrical ROIs centered on the actual screw holes', font='arial',
               position='upper_left', font_size=16, color='black')
    save_render(p, folder / '02_plate_with_cylindrical_rois.png')

    # 03: whole-plate stress field.
    p = pv.Plotter(off_screen=True, window_size=(1500, 1100))
    p.set_background('white')
    p.add_mesh(mesh, scalars='von_mises_MPa', preference='cell', cmap=stress_cmap(),
               above_color='#7a0403', clim=stress_limits(mesh), show_scalar_bar=True, scalar_bar_args=BAR_ARGS)
    p.add_axes()
    p.add_text('Elemental von Mises stress distribution in the plate', font='arial',
               position='upper_left', font_size=16, color='black')
    save_render(p, folder / '03_plate_elemental_stress.png')

    # 04: each selected region overlaid on the actual plate.
    for hole in holes:
        num = int(hole['id'])
        selection = selections[num]
        subset = mesh.extract_cells(selection)
        p = pv.Plotter(off_screen=True, window_size=(1400, 1050))
        p.set_background('white')
        p.add_mesh(mesh, color='lightgray', opacity=0.17)
        p.add_mesh(subset, scalars='von_mises_MPa', preference='cell', cmap=stress_cmap(),
                   show_edges=True, line_width=0.4, above_color='#7a0403', clim=stress_limits(mesh),
                   show_scalar_bar=True, scalar_bar_args=BAR_ARGS)
        p.add_mesh(make_cylinder(hole, config), color='red', style='wireframe', opacity=0.7)
        p.add_point_labels([hole['center_mm']], [f'Hole {num}'], font_family='arial',
                           font_size=18, text_color='black', point_size=0)
        p.add_axes()
        p.add_text(f'Selected plate elements intersecting the Hole {num} cylinder ROI', font='arial',
                   position='upper_left', font_size=16, color='black')
        save_render(p, folder / f'04_hole_{num:02d}_selected_elements.png')

    # 05: requested bar charts.
    labels = [str(row['hole_id']) for row in rows]
    weighted_values = [row['volume_weighted_mean_MPa'] for row in rows]
    element_mean_values = [row['element_mean_MPa'] for row in rows]
    annotations = [f"D={r['diameter_mm']:g} mm\nV={r['selected_element_volume_mm3']:.1f} mm³" for r in rows]
    bar_chart(labels, weighted_values,
              'Volume-weighted mean stress by screw hole (annotated ROI size)',
              'Volume-weighted mean von Mises stress (MPa)',
              folder / '05_volume_weighted_stress_by_hole.png', annotations=annotations)
    bar_chart(labels, weighted_values,
              'Volume-weighted mean stress by screw hole',
              'Volume-weighted mean von Mises stress (MPa)',
              folder / '05_volume_weighted_stress_by_hole_clean.png', annotations=None)
    bar_chart(labels, element_mean_values,
              'Element-mean stress by screw hole (annotated ROI size)',
              'Element mean von Mises stress (MPa)',
              folder / '05_element_mean_stress_by_hole.png', annotations=annotations)
    bar_chart(labels, element_mean_values,
              'Element-mean stress by screw hole',
              'Element mean von Mises stress (MPa)',
              folder / '05_element_mean_stress_by_hole_clean.png', annotations=None)

    # 06: orthographic YZ views from both sides, geometry and stress.
    bounds = mesh.bounds
    y_right = bounds[3] + max(8.0, (bounds[3] - bounds[2]) * 0.35)
    for sign, suffix in ((1, 'plus_x'), (-1, 'minus_x')):
        for mode in ('geometry', 'stress'):
            p = pv.Plotter(off_screen=True, window_size=(1600, 1250))
            p.set_background('white')
            if mode == 'stress':
                p.add_mesh(mesh, scalars='von_mises_MPa', preference='cell', cmap=stress_cmap(),
                           above_color='#7a0403', clim=stress_limits(mesh), show_scalar_bar=True, scalar_bar_args=BAR_ARGS)
            else:
                p.add_mesh(mesh, color='lightsteelblue', opacity=0.65)
            for hole in holes:
                p.add_mesh(make_cylinder(hole, config), color='black', style='wireframe', opacity=0.5)
                q = np.asarray(hole['center_mm'], float)
                label = q.copy(); label[1] = y_right
                p.add_lines(np.array([q, label]), color='black', width=1.2)
                p.add_point_labels(np.array([label]), [str(hole['id'])], font_family='arial',
                                   font_size=18, point_size=0, shape=None,
                                   text_color='black', always_visible=True)
            p.add_axes()
            title = 'Plate geometry and cylindrical ROI overview' if mode == 'geometry' else 'Plate von Mises stress in the YZ view'
            p.add_text(title, font='arial', position='upper_left', font_size=16, color='black')
            p.camera_position = yz_camera(mesh, sign)
            p.enable_parallel_projection()
            p.reset_camera()
            p.screenshot(str(folder / f'06_yz_{suffix}_{mode}.png'))
            p.close()

    # 07: isolated hole-3 and hole-3 on-plate YZ views retained from v4.
    h3 = next(h for h in holes if int(h['id']) == 3)
    r3 = next(row for row in rows if int(row['hole_id']) == 3)
    selected3 = mesh.extract_cells(selections[3])
    note3 = f"Hole 3 | D={r3['diameter_mm']:g} mm | H={r3['height_mm']:g} mm | selected V={r3['selected_element_volume_mm3']:.3f} mm³"
    p = pv.Plotter(off_screen=True, window_size=(1800, 1200))
    p.set_background('white')
    p.add_mesh(selected3, scalars='von_mises_MPa', preference='cell', cmap=stress_cmap(),
               above_color='#7a0403', clim=stress_limits(mesh), show_edges=True, line_width=0.7,
               show_scalar_bar=True, scalar_bar_args=BAR_ARGS)
    p.add_axes()
    p.add_text('Hole 3 isolated selected-region stress plot', font='arial',
               position='upper_left', font_size=16, color='black')
    p.add_text(note3, font='arial', position='lower_left', font_size=13, color='black')
    save_render(p, folder / '07_hole_03_isolated_mesh_stress.png')

    for sign, suffix in ((1, 'plus_x'), (-1, 'minus_x')):
        p = pv.Plotter(off_screen=True, window_size=(1800, 1250))
        p.set_background('white')
        p.add_mesh(mesh, color='lightgrey', opacity=0.22)
        p.add_mesh(selected3, scalars='von_mises_MPa', preference='cell', cmap=stress_cmap(),
                   above_color='#7a0403', clim=stress_limits(mesh), show_edges=True, show_scalar_bar=True,
                   scalar_bar_args=BAR_ARGS)
        p.add_mesh(make_cylinder(h3, config), color='black', style='wireframe', line_width=2)
        p.add_axes()
        p.add_text('Hole 3 selected region shown with the full plate (YZ view)', font='arial',
                   position='upper_left', font_size=16, color='black')
        p.add_text(note3, font='arial', position='lower_left', font_size=13, color='black')
        p.camera_position = yz_camera(mesh, sign)
        p.enable_parallel_projection()
        p.reset_camera()
        p.screenshot(str(folder / f'07_hole_03_on_plate_yz_{suffix}.png'))
        p.close()

    # 08: peak von Mises location in YZ views from both sides.
    for sign, suffix in ((1, 'plus_x'), (-1, 'minus_x')):
        p = pv.Plotter(off_screen=True, window_size=(1600, 1250))
        p.set_background('white')
        p.add_mesh(mesh, scalars='von_mises_MPa', preference='cell', cmap=stress_cmap(),
                   above_color='#7a0403', clim=stress_limits(mesh), show_scalar_bar=True, scalar_bar_args=BAR_ARGS)
        p.add_axes()
        p.add_text('Peak von Mises stress location in the plate (YZ view)', font='arial',
                   position='upper_left', font_size=16, color='black')
        add_peak_annotation(p, mesh, stress, sign)
        p.camera_position = yz_camera(mesh, sign)
        p.enable_parallel_projection()
        p.reset_camera()
        p.screenshot(str(folder / f'08_peak_vm_yz_{suffix}.png'))
        p.close()

    print(f'Actual-mesh figures written to {folder}')
