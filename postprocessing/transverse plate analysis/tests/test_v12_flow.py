"""Static regression checks for the two intentional v12 gate bypasses."""
import unittest
from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parents[1]

class V12WorkflowTests(unittest.TestCase):
    def test_run_all_has_no_mandatory_review_return(self):
        src=(ROOT/'run_all.py').read_text(encoding='utf8')
        self.assertNotIn('STOP FOR MANDATORY GEOMETRY REVIEW',src)
        self.assertIn("shared['approval_mode_v12']='AUTOMATIC_CONTINUATION_NOT_HUMAN_APPROVAL'",src)
        ast.parse(src)

    def test_load_sharing_preview_checks_actual_geometry_not_manual_flags(self):
        src=(ROOT/'geometry_approval_v11.py').read_text(encoding='utf8')
        self.assertIn('approved=not flags',src)
        self.assertIn('AUTO_CONTINUE_WITH_PREVIEW_NOT_HUMAN_APPROVAL',src)
        ast.parse(src)

if __name__=='__main__':unittest.main()
