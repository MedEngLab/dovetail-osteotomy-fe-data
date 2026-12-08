"""Select one load case without changing the reconstruction's torsion design."""
from copy import deepcopy
import math


COMPRESSION_CASES = {
    'transverse_plate': tuple('ABCD'),
    'dovetail_plate': tuple('ABCD'),
    'transverse_nail': tuple('ABCD'),
    'dovetail_nail': tuple('ABCDE'),
}


def mesh_sizes_for_load(profile, load_case):
    """An explicit per-load map overrides the legacy torsion/default map."""
    return dict(profile['load_cases'][load_case].get('mesh_sizes_mm', profile['mesh_sizes_mm']))


def unconfirmed_mesh_sizes(profile, load_case):
    return [case for case, size in mesh_sizes_for_load(profile, load_case).items() if size is None]


def validate_load_meshes(profile, load_case):
    sizes = mesh_sizes_for_load(profile, load_case)
    expected = COMPRESSION_CASES[profile['reconstruction_id']] if load_case == 'compression' else tuple(profile['mesh_sizes_mm'])
    if tuple(sizes) != expected:
        raise ValueError(f'{load_case}: expected ordered mesh stages {", ".join(expected)}')
    if load_case == 'torsion' and sizes != profile['mesh_sizes_mm']:
        raise ValueError('Torsion mesh sizes must retain the prescribed reconstruction design')
    hole=profile['load_cases'][load_case].get('convergence_hole_id',profile['convergence_hole_id'])
    expected_hole=8 if load_case=='compression' and profile['implant_kind']=='plate' else 3
    if hole!=expected_hole:
        raise ValueError(f'{load_case}: convergence must use refinement hole {expected_hole}')
    previous = None
    for case, size in sizes.items():
        # A null is an explicit pending measurement, never a guessed mesh size.
        if size is None and load_case == 'compression':
            continue
        if isinstance(size, bool) or not isinstance(size, (float, int)) or not math.isfinite(size) or size <= 0:
            raise ValueError(f'{load_case} {case}: mesh size must be a finite positive number in mm')
        if previous is not None and size >= previous:
            raise ValueError(f'{load_case}: mesh sizes must decrease from A toward the finest stage')
        previous = size


def profile_for_load(profile, load_case, require_sizes=False):
    """Return an independent effective profile for runtime and report routing."""
    result = deepcopy(profile)
    result['mesh_sizes_mm'] = mesh_sizes_for_load(profile, load_case)
    result['active_load_case'] = load_case
    result['convergence_hole_id'] = profile['load_cases'][load_case].get('convergence_hole_id',profile.get('convergence_hole_id'))
    if require_sizes:
        pending = unconfirmed_mesh_sizes(profile, load_case)
        if pending:
            raise ValueError(f'{load_case}: confirm refinement mesh sizes (mm) for {", ".join(pending)} '
                             'in analysis_config.json -> load_cases -> compression -> mesh_sizes_mm before analysis')
    return result
