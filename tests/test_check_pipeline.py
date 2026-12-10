"""Strict learned-B mode must never silently fall back to the rule baseline."""
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.check_pipeline import main, missing_context_files, settings


class PipelineReadinessTests(unittest.TestCase):
    def test_missing_all_three_heads_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            missing=missing_context_files(directory)
            self.assertEqual(len(missing),6)
            for task in ['assertion','timing','subject']:
                self.assertTrue(any(task in item for item in missing))

    def test_default_mode_refuses_missing_models_before_running_pipeline(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            'sys.argv',['check_pipeline','--input','not-needed.txt','--context-dir',directory,
                        '--output',str(Path(directory)/'result.json')]
        ), patch('scripts.check_pipeline.run_pipeline') as run, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(),1)
            run.assert_not_called()

    def test_temporary_settings_are_restored_after_failure(self):
        with patch.dict(os.environ,{'CLAIM_CONTEXT_BACKEND':'auto'}):
            with self.assertRaises(RuntimeError):
                with settings({'CLAIM_CONTEXT_BACKEND':'rules'}):
                    self.assertEqual(os.environ['CLAIM_CONTEXT_BACKEND'],'rules')
                    raise RuntimeError('test')
            self.assertEqual(os.environ['CLAIM_CONTEXT_BACKEND'],'auto')


if __name__=='__main__':
    unittest.main()
