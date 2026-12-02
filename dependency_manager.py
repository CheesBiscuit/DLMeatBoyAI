import importlib
import re
import subprocess
import sys
from pathlib import Path


_MODULE_DISTRIBUTIONS = {
    'gymnasium': 'gymnasium',
    'matplotlib': 'matplotlib',
    'numpy': 'numpy',
    'pygame': 'pygame',
    'scipy': 'scipy',
    'torch': 'torch',
}
_REQUIREMENTS_PATH = Path(__file__).with_name('requirements.txt')


def _normalized_name(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def _project_requirements():
    requirements = {}
    with _REQUIREMENTS_PATH.open(encoding='utf-8') as file:
        for line in file:
            requirement = line.strip()
            if not requirement or requirement.startswith('#'):
                continue
            match = re.match(r'^([A-Za-z0-9][A-Za-z0-9._-]*)', requirement)
            if match is None:
                raise ValueError(f'Unsupported requirement: {requirement}')
            requirements[_normalized_name(match.group(1))] = requirement
    return requirements


def ensure_dependencies(*modules):
    """Import requested project dependencies, installing packages that fail to load."""
    if not modules:
        modules = tuple(_MODULE_DISTRIBUTIONS)

    requirements = _project_requirements()
    for module in modules:
        distribution = _MODULE_DISTRIBUTIONS.get(module)
        if distribution is None:
            raise ValueError(f'Unknown project dependency module: {module}')
        requirement = requirements.get(_normalized_name(distribution))
        if requirement is None:
            raise RuntimeError(
                f'{distribution} is missing from {_REQUIREMENTS_PATH.name}.'
            )

        try:
            importlib.import_module(module)
            continue
        except ImportError:
            print(
                f'Unable to load {module}; installing {requirement} into '
                f'{sys.executable}.',
                flush=True,
            )

        try:
            subprocess.run(
                [sys.executable, '-m', 'pip', 'install', requirement],
                check=True,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f'Failed to install {requirement}. Check the pip output and '
                'try installing the project requirements manually.'
            ) from error

        try:
            importlib.import_module(module)
        except ImportError as error:
            raise RuntimeError(
                f'{module} still cannot be imported after installing '
                f'{requirement}.'
            ) from error
