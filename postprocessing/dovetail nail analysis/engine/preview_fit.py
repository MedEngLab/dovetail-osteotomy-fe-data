"""Fact-based, geometry-only review of fitted hole axes before approval.

Uses plate_results.vtu from the actual RST, never an invented plate surface.
Produces one PNG of all 8 fitted cylinders plus a numerical CSV of fit quality.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pyvista as pv

# Apply Arial-like font settings in the VTK figures.
pv.global_theme.font.family = 'arial'
pv.global_theme.font.size = 14


def main(mesh_path, config_path, outdir):
    """Plot the actual nail, fitted axis vectors and selected cylindrical ROIs."""
    mesh = pv.read(mesh_path)
    cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    holes = sorted(cfg['holes'], key=lambda h: int(h['id']))

    # Export fit-diagnostic values, when available.
    rows = []
    diag = {int(h['id']): h for h in cfg.get('fit_diagnostics', [])}
    for hole in holes:
        h = diag.get(int(hole['id']))
        if h:
            rows.append({k: h.get(k, '') for k in ['id', 'inner_radius_mm', 'outer_radius_mm',
                                                   'median_radial_residual_mm', 'p90_radial_residual_mm',
                                                   'two_radii_resolved', 'fit_status']})
    if rows:
        with (out / '00_axis_fit_quality.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    center = np.asarray(mesh.center, float)
    distance = max(mesh.length * 2.5, 100.0)
    y_label = mesh.bounds[3] + max(8.0, (mesh.bounds[3] - mesh.bounds[2]) * 0.45)

    for sign, suffix in ((1, 'plus_x'), (-1, 'minus_x')):
        plot = pv.Plotter(off_screen=True, window_size=(1800, 1300))
        plot.set_background('white')
        plot.add_mesh(mesh, color='lightgrey', opacity=0.45)
        for h in holes:
            axis = np.asarray(h.get('axis', cfg['default_axis']), float)
            axis /= np.linalg.norm(axis)
            c = np.asarray(h['center_mm'], float)
            d = float(h.get('diameter_mm', cfg['default_diameter_mm']))
            height = float(h.get('height_mm', cfg['default_height_mm']))
            plot.add_mesh(pv.Cylinder(center=c, direction=axis, radius=d / 2, height=height,
                                      resolution=96), color='orange', opacity=0.24, show_edges=True)
            plot.add_arrows(c[None, :], axis[None, :], mag=7, color='black')
            q = c.copy(); q[1] = y_label
            plot.add_lines(np.array([c, q]), color='black', width=1)
            plot.add_point_labels(np.array([q]), [str(h['id'])], font_family='arial',
                                  font_size=20, point_size=0, shape=None,
                                  text_color='black', always_visible=True)
        plot.add_axes()
        plot.add_text('Geometry review: fitted axes and cylindrical regions on the actual nail',
                      font='arial', position='upper_left', font_size=16, color='black')
        plot.camera_position = [(center[0] + sign * distance, center[1], center[2]), tuple(center), (0, 0, 1)]
        plot.enable_parallel_projection()
        plot.reset_camera()
        plot.screenshot(str(out / f'00_axes_fitted_to_actual_plate_yz_{suffix}.png'))
        if sign == 1:
            plot.screenshot(str(out / '00_axes_fitted_to_actual_plate.png'))
        plot.close()
    from publication_views import write_nail_numbering
    write_nail_numbering(mesh,cfg,out)
    print('Saved geometry review for both YZ sides in', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mesh', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('load_cases/torsion/studies/A/geometry_review'))
    args = parser.parse_args()
    main(args.mesh, args.config, args.output)
