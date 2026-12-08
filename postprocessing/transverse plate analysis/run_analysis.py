from pathlib import Path
import sys
from framework.study_launch import main
if __name__ == "__main__":
    sys.exit(main(Path(__file__).resolve().parent))
