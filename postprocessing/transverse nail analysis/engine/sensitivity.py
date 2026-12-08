"""SYS-8 diameter sensitivity using the approved hole centers/axes and whole intersecting cells."""
from __future__ import annotations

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

# Requested sensitivity diameters for v6.
DIAMETERS = (5.5, 6.0, 6.5, 7.0)

# Use Arial throughout the matplotlib figures.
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
    """Percent change from the previous value, used for convergence-style tables."""
    return float('nan') if old_value == 0 or not np.isfinite(old_value) or not np.isfinite(new_value) else 100.0 * (new_value - old_value) / abs(old_value)


def write_percent_table(subrows, x_key, y_key, output_path):
    """Write a CSV table of percent changes between subsequent points.

    The input rows must already be sorted in the intended plotting order.
    """
    records = []
    for prev, cur in zip(subrows, subrows[1:]):
        records.append({
            'hole_id': cur['hole_id'],
            'previous_' + x_key: prev[x_key],
            'current_' + x_key: cur[x_key],
            'previous_' + y_key: prev[y_key],
            'current_' + y_key: cur[y_key],
            'percent_change_in_' + y_key: percent_change(cur[y_key], prev[y_key]),
        })
    with output_path.open('w', newline='', encoding='utf-8-sig') as stream:
        fieldnames = list(records[0].keys()) if records else [
            'hole_id', 'previous_' + x_key, 'current_' + x_key,
            'previous_' + y_key, 'current_' + y_key,
            'percent_change_in_' + y_key,
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{k:('' if isinstance(v,float) and not np.isfinite(v) else v) for k,v in row.items()} for row in records])


def save_split_plot(x, y1, y2, xlabel, ylabel, title, output_path, note_labels=None):
    """Save one standalone PNG showing the weighted mean and the median together."""
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.plot(x, y1, '-o', linewidth=2.0, label='Volume-weighted mean')
    ax.plot(x, y2, '-s', linewidth=2.0, label='Element median')
    ax.set_xlabel(xlabel)
    if xlabel == 'Cylinder diameter (mm)':
        # Exactly the four tested diameter values, never intermediate defaults.
        ax.set_xticks([5.5, 6.0, 6.5, 7.0], ['5.5', '6.0', '6.5', '7.0'])
        ax.set_xlim(5.35, 7.15)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()
    if note_labels is not None:
        for xx, yy, txt in zip(x, y1, note_labels):
            if not np.isfinite(xx) or not np.isfinite(yy):continue
            ax.annotate(txt, (xx, yy), xytext=(0, 7), textcoords='offset points',
                        ha='center', fontsize=8)
    if not np.all(np.isfinite(y1)):
        ax.text(.02,.02,'N/A selections appear as gaps; see CSV status',transform=ax.transAxes,fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def run(study, config_file, diameters=DIAMETERS, height=12.0):
    """Run the requested SYS-8 diameter sensitivity study and export all tables/plots."""
    study = Path(study)
    config_file = Path(config_file)
    config = json.loads(config_file.read_text(encoding='utf8'))
    if not config.get('review_approved', False):
        raise ValueError('Review and approve fitted geometry first')

    mesh = pv.read(study / 'plate_results.vtu')
    stress = np.asarray(mesh.cell_data['von_mises_MPa'], float)
    vols = np.asarray(mesh.compute_cell_sizes(length=False, area=False, volume=True).cell_data['Volume'], float)
    if not np.all(np.isfinite(stress)) or not np.all(np.isfinite(vols)) or np.any(vols <= 0):
        raise ValueError('Bad stress or cell volumes')

    out = study / 'output' / 'sensitivity'
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    for hole in sorted(config['holes'], key=lambda x: int(x['id'])):
        hid = int(hole['id'])
        for diameter in diameters:
            ids = select_region(mesh, hole['center_mm'], hole.get('axis', config['default_axis']), float(diameter), float(height))
            if len(ids) == 0:
                missing=float('nan')
                rows.append(dict(hole_id=hid,diameter_mm=float(diameter),height_mm=float(height),
                    selected_element_count=0,selected_element_volume_mm3=0.,
                    geometric_cylinder_volume_mm3=float(np.pi*(diameter/2)**2*height),
                    volume_weighted_mean_MPa=missing,element_mean_MPa=missing,element_median_MPa=missing,
                    volume_weighted_median_MPa=missing,weighted_mean_per_volume_MPa_per_mm3=missing,
                    element_mean_per_volume_MPa_per_mm3=missing,median_per_volume_MPa_per_mm3=missing,
                    selection_status='EMPTY_ROI_NO_MATERIAL_STRESS_UNAVAILABLE'))
                print(f'WARNING Hole {hid}, D={diameter:g} mm: empty material selection; stress unavailable',flush=True)
                continue
            v = vols[ids]
            s = stress[ids]
            volume = float(v.sum())
            wm = float(np.dot(s, v) / volume)
            em = float(s.mean())
            med = float(np.median(s))
            rows.append(dict(
                hole_id=hid,
                diameter_mm=float(diameter),
                height_mm=float(height),
                selected_element_count=len(ids),
                selected_element_volume_mm3=volume,
                geometric_cylinder_volume_mm3=float(np.pi * (diameter / 2) ** 2 * height),
                volume_weighted_mean_MPa=wm,
                element_mean_MPa=em,
                element_median_MPa=med,
                volume_weighted_median_MPa=volume_weighted_median(s, v),
                weighted_mean_per_volume_MPa_per_mm3=wm / volume,
                element_mean_per_volume_MPa_per_mm3=em / volume,
                median_per_volume_MPa_per_mm3=med / volume,
                selection_status='MATERIAL_SELECTED',
            ))
            print(f'Hole {hid}, D={diameter:g} mm: {len(ids)} elements, V={volume:.3f} mm³, weighted mean={wm:.3f} MPa', flush=True)

        # Subset rows for this hole.
        sub = sorted([r for r in rows if r['hole_id'] == hid], key=lambda r: r['diameter_mm'])
        x_vol = [r['selected_element_volume_mm3'] for r in sub]
        x_dia = [r['diameter_mm'] for r in sub]
        y_mean = [r['volume_weighted_mean_MPa'] for r in sub]
        y_med = [r['element_median_MPa'] for r in sub]
        y_mean_norm = [r['weighted_mean_per_volume_MPa_per_mm3'] for r in sub]
        y_med_norm = [r['median_per_volume_MPa_per_mm3'] for r in sub]

        # Original combined 2x2 figure retained, now with clear subplot titles and Arial fonts.
        fig, ax = plt.subplots(2, 2, figsize=(12.0, 8.8), sharex='col')
        ax[0, 0].plot(x_vol, y_mean, '-o', label='Volume-weighted mean')
        ax[0, 0].plot(x_vol, y_med, '-s', label='Element median')
        ax[0, 0].set_title('Stress vs selected full-element volume')
        ax[0, 0].set_ylabel('von Mises stress (MPa)')
        ax[0, 0].set_xlabel('Selected full-element volume (mm³)')
        ax[0, 0].grid(alpha=0.25)
        ax[0, 0].legend()
        for xx, rr in zip(x_vol, sub):
            if not np.isfinite(rr['volume_weighted_mean_MPa']):continue
            ax[0, 0].annotate(f'D={rr["diameter_mm"]:g}', (xx, rr['volume_weighted_mean_MPa']),
                              xytext=(0, 8), textcoords='offset points', ha='center', fontsize=8)

        ax[0, 1].plot(x_dia, y_mean, '-o', label='Volume-weighted mean')
        ax[0, 1].plot(x_dia, y_med, '-s', label='Element median')
        ax[0, 1].set_title('Stress vs cylinder diameter')
        ax[0, 1].set_ylabel('von Mises stress (MPa)')
        ax[0, 1].set_xlabel('Cylinder diameter (mm)')
        ax[0, 1].set_xticks([5.5, 6.0, 6.5, 7.0], ['5.5', '6.0', '6.5', '7.0'])
        ax[0, 1].set_xlim(5.35, 7.15)
        ax[0, 1].grid(alpha=0.25)
        ax[0, 1].legend()

        ax[1, 0].plot(x_vol, y_mean_norm, '-o', label='Volume-weighted mean / volume')
        ax[1, 0].plot(x_vol, y_med_norm, '-s', label='Element median / volume')
        ax[1, 0].set_title('Normalized stress vs selected full-element volume')
        ax[1, 0].set_ylabel('Stress / selected volume (MPa/mm³)')
        ax[1, 0].set_xlabel('Selected full-element volume (mm³)')
        ax[1, 0].grid(alpha=0.25)
        ax[1, 0].legend()

        ax[1, 1].plot(x_dia, y_mean_norm, '-o', label='Volume-weighted mean / volume')
        ax[1, 1].plot(x_dia, y_med_norm, '-s', label='Element median / volume')
        ax[1, 1].set_title('Normalized stress vs cylinder diameter')
        ax[1, 1].set_ylabel('Stress / selected volume (MPa/mm³)')
        ax[1, 1].set_xlabel('Cylinder diameter (mm)')
        ax[1, 1].set_xticks([5.5, 6.0, 6.5, 7.0], ['5.5', '6.0', '6.5', '7.0'])
        ax[1, 1].set_xlim(5.35, 7.15)
        ax[1, 1].grid(alpha=0.25)
        ax[1, 1].legend()

        fig.suptitle(f'Reference-A sensitivity study | Hole {hid} | Cylinder height = {height:g} mm' + (' | Empty ROIs: N/A' if any(r['selected_element_count']==0 for r in sub) else ''))
        fig.tight_layout()
        fig.savefig(out / f'hole_{hid:02d}_diameter_sensitivity.png', dpi=300)
        plt.close(fig)

        # Additional split figures: same content as the four panels, but one PNG each.
        dia_labels = [f'D={d:g} mm' for d in x_dia]
        save_split_plot(x_vol, y_mean, y_med,
                        'Selected full-element volume (mm³)', 'von Mises stress (MPa)',
                        f'Hole {hid} | Volume-weighted mean and element median vs selected full-element volume',
                        out / f'hole_{hid:02d}_stress_vs_selected_volume.png', note_labels=dia_labels)
        save_split_plot(x_dia, y_mean, y_med,
                        'Cylinder diameter (mm)', 'von Mises stress (MPa)',
                        f'Hole {hid} | Volume-weighted mean and element median vs cylinder diameter',
                        out / f'hole_{hid:02d}_stress_vs_diameter.png')
        save_split_plot(x_vol, y_mean_norm, y_med_norm,
                        'Selected full-element volume (mm³)', 'Stress / selected volume (MPa/mm³)',
                        f'Hole {hid} | Normalized weighted mean and normalized element median vs selected full-element volume',
                        out / f'hole_{hid:02d}_normalized_stress_vs_selected_volume.png', note_labels=dia_labels)
        save_split_plot(x_dia, y_mean_norm, y_med_norm,
                        'Cylinder diameter (mm)', 'Stress / selected volume (MPa/mm³)',
                        f'Hole {hid} | Normalized weighted mean and normalized element median vs cylinder diameter',
                        out / f'hole_{hid:02d}_normalized_stress_vs_diameter.png')

        # Percent-difference CSV tables requested for the sensitivity study.
        write_percent_table(sub, 'diameter_mm', 'volume_weighted_mean_MPa',
                            out / f'hole_{hid:02d}_percent_change_weighted_mean_vs_diameter.csv')
        write_percent_table(sub, 'diameter_mm', 'element_median_MPa',
                            out / f'hole_{hid:02d}_percent_change_element_median_vs_diameter.csv')
        write_percent_table(sub, 'selected_element_volume_mm3', 'volume_weighted_mean_MPa',
                            out / f'hole_{hid:02d}_percent_change_weighted_mean_vs_selected_volume.csv')
        write_percent_table(sub, 'selected_element_volume_mm3', 'element_median_MPa',
                            out / f'hole_{hid:02d}_percent_change_element_median_vs_selected_volume.csv')

    # Global sensitivity CSV across all holes/diameters.
    with (out / 'diameter_sensitivity.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows([{k:('' if isinstance(v,float) and not np.isfinite(v) else v) for k,v in row.items()} for row in rows])
    with (out/'sensitivity_warnings.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=['hole_id','diameter_mm','selection_status']);writer.writeheader()
        writer.writerows({k:r[k] for k in writer.fieldnames} for r in rows if r['selected_element_count']==0)
    print('Saved sensitivity outputs:', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', default='load_cases/torsion/studies/A')
    parser.add_argument('--config', default='config/holes_fitted.json')
    parser.add_argument('--height', type=float, default=12.0)
    args = parser.parse_args()
    run(args.study, args.config, height=args.height)
