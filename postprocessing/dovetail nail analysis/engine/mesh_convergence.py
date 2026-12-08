"""Fixed-ROI screw-hole mesh convergence across four independent exported meshes."""
from __future__ import annotations

from model_runtime import (SETTINGS, CASES, SIZES, ROLES, BODY_REFS, BONE_REFS, BODY_LABELS, PROXIMAL_REF, DISTAL_REF, GRAFT_REF, IMPLANT_REF, EXPECTED_HOLE_IDS, INTERFACE_PAIRS, SELECTED_CONTACT_IDS, LOAD_DESCRIPTION, selected_contact_ids, state_time, refinement_text)

import argparse
import csv
import json
from pathlib import Path

from metric_utils import volume_weighted_median
import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analyze_plate import select_region

# User-provided screw-3 contact-mesh targets.
SIZES = SETTINGS['mesh_sizes_mm']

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


def percent_change(new_value: float, old_value: float) -> float:
    return float('nan') if old_value == 0 else 100.0 * (new_value - old_value) / abs(old_value)


def write_percent_table(rows, x_key, y_key, output_path):
    """Write percent differences between subsequent convergence points."""
    records = []
    for prev, cur in zip(rows, rows[1:]):
        records.append({
            'study_previous': prev['study'],
            'study_current': cur['study'],
            'previous_' + x_key: prev[x_key],
            'current_' + x_key: cur[x_key],
            'previous_' + y_key: prev[y_key],
            'current_' + y_key: cur[y_key],
            'percent_change_in_' + y_key: percent_change(cur[y_key], prev[y_key]),
        })
    with output_path.open('w', newline='', encoding='utf-8-sig') as stream:
        fieldnames = list(records[0].keys()) if records else [
            'study_previous', 'study_current', 'previous_' + x_key, 'current_' + x_key,
            'previous_' + y_key, 'current_' + y_key, 'percent_change_in_' + y_key,
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def run(root, config_file, hole_id=3, diameter=None, height=12.0, output_folder=None):
    """Evaluate the fixed ROI across A–D and export convergence tables/plots."""
    root = Path(root)
    config = json.loads(Path(config_file).read_text(encoding='utf8'))
    if not config.get('review_approved'):
        raise ValueError('Approve the original reference geometry before convergence')
    hole = next((h for h in config['holes'] if int(h['id']) == hole_id), None)
    if hole is None:
        raise ValueError('Hole ID missing')
    D = float(diameter if diameter is not None else hole.get('diameter_mm', config['default_diameter_mm']))
    rows = []

    for study, size in SIZES.items():
        path = root / study / 'plate_results.vtu'
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}: export this refinement first')
        mesh = pv.read(path)
        volumes = np.asarray(mesh.compute_cell_sizes(length=False, area=False, volume=True).cell_data['Volume'], float)
        stress = np.asarray(mesh.cell_data['von_mises_MPa'], float)
        if not np.all(np.isfinite(volumes)) or np.any(volumes <= 0) or not np.all(np.isfinite(stress)):
            raise ValueError(f'Invalid cell values: {study}')
        ids = select_region(mesh, hole['center_mm'], hole.get('axis', config['default_axis']), D, height)
        if not len(ids):
            raise ValueError(f'Empty ROI for {study}')
        v = volumes[ids]
        s = stress[ids]
        V = float(v.sum())
        wm = float(np.dot(v, s) / V)
        med = float(np.median(s))
        em = float(np.mean(s))
        rows.append(dict(
            study=study,
            contact_mesh_size_mm=size,
            hole_id=hole_id,
            cylinder_diameter_mm=D,
            cylinder_height_mm=height,
            selected_volume_mm3=V,
            number_of_elements=len(ids),
            volume_weighted_mean_MPa=wm,
            element_mean_MPa=em,
            element_median_MPa=med,
            volume_weighted_median_MPa=volume_weighted_median(s, v),
            weighted_mean_per_volume_MPa_per_mm3=wm / V,
            median_per_volume_MPa_per_mm3=med / V,
        ))
        print(f'{study}: contact target {size:g} mm, selected V={V:.3f} mm³, mean={wm:.3f} MPa, median={med:.3f} MPa')

    out = Path(output_folder) if output_folder is not None else root / 'convergence'
    out.mkdir(parents=True, exist_ok=True)

    # Main convergence CSV.
    with (out / f'hole_{hole_id:02d}_mesh_convergence.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Requested percent-difference tables.
    write_percent_table(rows, 'contact_mesh_size_mm', 'selected_volume_mm3',
                        out / f'hole_{hole_id:02d}_percent_change_selected_volume_vs_mesh.csv')
    write_percent_table(rows, 'contact_mesh_size_mm', 'volume_weighted_mean_MPa',
                        out / f'hole_{hole_id:02d}_percent_change_weighted_mean_vs_mesh.csv')

    xx = np.arange(len(rows))
    labels = [f'{r["study"]}\n{r["contact_mesh_size_mm"]:g} mm' for r in rows]

    # Combined trend figure retained.
    fig, ax = plt.subplots(figsize=(10.2, 6.0))
    ax.plot(xx, [r['volume_weighted_mean_MPa'] for r in rows], '-o', label='Volume-weighted mean')
    ax.plot(xx, [r['element_median_MPa'] for r in rows], '-s', label='Element median')
    ax.set_xticks(xx, labels)
    ax.set_xlabel('Successive screw–plate contact mesh refinement')
    ax.set_ylabel('von Mises stress (MPa)')
    ax.set_title(f'Hole {hole_id} | Fixed cylindrical ROI (D={D:g} mm, H={height:g} mm)')
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f'hole_{hole_id:02d}_mesh_convergence.png', dpi=300)
    plt.close(fig)

    # Separate figures retained for readability.
    for key, label, tag in (
        ('volume_weighted_mean_MPa', 'Volume-weighted mean', 'volume_weighted_mean'),
        ('element_median_MPa', 'Element median', 'element_median'),
    ):
        fig, ax = plt.subplots(figsize=(10.0, 5.8))
        vals = [r[key] for r in rows]
        ax.plot(xx, vals, '-o', linewidth=2)
        ax.set_xticks(xx, labels)
        ax.set_xlabel('Screw 3 contact mesh-size target')
        ax.set_ylabel('von Mises stress (MPa)')
        ax.set_title(f'Hole {hole_id} | {label} mesh trend | D={D:g} mm, H={height:g} mm')
        for i, val in enumerate(vals):
            ax.annotate(f'{val:.2f} MPa', (i, val), xytext=(0, 10), textcoords='offset points', ha='center', fontsize=9)
        ax.grid(alpha=0.25)
        ax.margins(y=0.15)
        fig.tight_layout()
        fig.savefig(out / f'hole_{hole_id:02d}_{tag}_mesh_convergence.png', dpi=300)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    vals = [r['selected_volume_mm3'] for r in rows]
    ax.plot(xx, vals, '-o', linewidth=2)
    ax.set_xticks(xx, labels)
    ax.set_xlabel('Mesh refinement')
    ax.set_ylabel('Selected full-element volume (mm³)')
    ax.set_title(f'Hole {hole_id} | ROI volume variation with discretization | D={D:g} mm, H={height:g} mm')
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / f'hole_{hole_id:02d}_selected_volume_convergence.png', dpi=300)
    plt.close(fig)
    # V13 additive figures: same numerical series as legacy plots, but x tick
    # labels contain only the refinement target (mm), without A/B/C/D.
    size_labels = [f'{r["contact_mesh_size_mm"]:g}' for r in rows]
    fig, ax = plt.subplots(figsize=(10.2, 6.0))
    ax.plot(xx, [r['volume_weighted_mean_MPa'] for r in rows], '-o', label='Volume-weighted mean')
    ax.plot(xx, [r['element_median_MPa'] for r in rows], '-s', label='Element median')
    ax.set_xticks(xx, size_labels)
    ax.set_xlabel('Contact mesh-size target (mm)')
    ax.set_ylabel('von Mises stress (MPa)')
    ax.set_title(f'Hole {hole_id} | Stress convergence | D={D:g} mm, H={height:g} mm')
    ax.grid(alpha=.25);ax.legend();fig.tight_layout()
    fig.savefig(out / f'hole_{hole_id:02d}_mesh_convergence_mesh_size_only.png', dpi=300)
    plt.close(fig)
    for key, label, tag in (
        ('volume_weighted_mean_MPa', 'Volume-weighted mean', 'volume_weighted_mean'),
        ('element_median_MPa', 'Element median', 'element_median'),
        ('selected_volume_mm3', 'Selected full-element volume', 'selected_volume'),
    ):
        fig, ax = plt.subplots(figsize=(10.0, 5.8))
        ys=[r[key] for r in rows]
        ax.plot(xx,ys,'-o',linewidth=2)
        ax.set_xticks(xx,size_labels)
        ax.set_xlabel('Contact mesh-size target (mm)')
        ax.set_ylabel('Selected full-element volume (mm³)' if tag=='selected_volume' else 'von Mises stress (MPa)')
        ax.set_title(f'Hole {hole_id} | {label} vs contact mesh-size target | D={D:g} mm, H={height:g} mm')
        ax.grid(alpha=.25);fig.tight_layout()
        fig.savefig(out / f'hole_{hole_id:02d}_{tag}_mesh_size_only.png', dpi=300)
        plt.close(fig)
    print('Saved convergence:', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--studies', default='load_cases/torsion/studies')
    parser.add_argument('--config', default='config/holes_fitted.json')
    parser.add_argument('--hole', type=int, default=3)
    parser.add_argument('--diameter', type=float, default=None)
    parser.add_argument('--height', type=float, default=12.0)
    args = parser.parse_args()
    run(args.studies, args.config, args.hole, args.diameter, args.height)
