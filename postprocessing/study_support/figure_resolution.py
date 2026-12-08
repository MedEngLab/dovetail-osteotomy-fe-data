"""Apply the project export resolution while preserving frozen plotting sources."""
from functools import wraps
from pathlib import Path
import argparse
import runpy
import sys

DPI = 300


def run_script(script, arguments=()):
    """Run a legacy entrypoint with 300 dpi exports, including explicit old DPI values.

    Figure dimensions, plotted values, styles and native geometry are unchanged.
    The temporary override is scoped to this invocation and restored on exit.
    """
    from matplotlib.figure import Figure
    original_savefig = Figure.savefig
    original_arguments = sys.argv
    original_path = list(sys.path)

    @wraps(original_savefig)
    def savefig_300(figure, *args, **kwargs):
        kwargs['dpi'] = DPI
        return original_savefig(figure, *args, **kwargs)

    script = Path(script).resolve()
    Figure.savefig = savefig_300
    sys.argv = [str(script), *arguments]
    sys.path.insert(0, str(script.parent))
    try:
        return runpy.run_path(str(script), run_name='__main__')
    finally:
        Figure.savefig = original_savefig
        sys.argv = original_arguments
        sys.path[:] = original_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--script', required=True, type=Path)
    args, remaining = parser.parse_known_args()
    run_script(args.script, remaining)