import unittest
from unittest.mock import patch

import dependency_manager


class DependencyManagerTests(unittest.TestCase):
    def test_installs_requirement_when_module_cannot_be_imported(self):
        with (
            patch.object(dependency_manager.importlib, 'import_module') as import_module,
            patch.object(dependency_manager.subprocess, 'run') as run,
        ):
            import_module.side_effect = [ImportError('missing module'), object()]

            dependency_manager.ensure_dependencies('numpy')

        run.assert_called_once_with(
            [
                dependency_manager.sys.executable,
                '-m',
                'pip',
                'install',
                'numpy>=1.24',
            ],
            check=True,
        )
        self.assertEqual(import_module.call_count, 2)

    def test_rejects_unknown_modules(self):
        with self.assertRaisesRegex(ValueError, 'Unknown project dependency'):
            dependency_manager.ensure_dependencies('not_a_project_dependency')


if __name__ == '__main__':
    unittest.main()
