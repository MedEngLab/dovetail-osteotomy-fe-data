"""Regenerate the independent dovetail-plate friction-coefficient sensitivity study."""
from pathlib import Path
from study_support.friction_sensitivity import main

if __name__ == '__main__':
    raise SystemExit(main(Path(__file__).resolve().parent))
