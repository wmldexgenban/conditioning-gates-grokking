"""Validate that all local imports in shipped code resolve within the package."""
import ast
import sys
from pathlib import Path

def extract_local_imports(filepath):
    """Extract local module imports from a Python file."""
    try:
        with open(filepath, encoding='utf-8') as f:
            tree = ast.parse(f.read(), filename=str(filepath))
    except SyntaxError:
        return []

    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name.split('.')[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module and not node.level:
                imports.append(node.module.split('.')[0])
    return imports

code_root = Path(__file__).parent / 'code'
all_scripts = list(code_root.glob('*.py')) + list(code_root.glob('experiments/*.py'))
provided_modules = {'src'} | {p.stem for p in code_root.glob('*.py') if not p.name.startswith('_test')}

# Standard library modules to ignore
stdlib = {'__future__', 'os', 'sys', 'json', 'argparse', 'pathlib', 'typing',
          'dataclasses', 'functools', 'itertools', 'collections', 'math', 're'}

missing = []
for script in all_scripts:
    local_imports = [m for m in extract_local_imports(script)
                     if m in {'src', 'experiments'} or m.startswith('_') or m.startswith('fig')]
    for imp in local_imports:
        if imp == 'src' or imp == 'experiments' or imp in stdlib:
            continue
        if imp not in provided_modules:
            missing.append(f"{script.relative_to(code_root)}: imports missing '{imp}'")

if missing:
    print("MISSING IMPORTS:")
    for m in missing:
        print(f"  {m}")
    sys.exit(1)
else:
    print(f"OK: All local imports resolve ({len(all_scripts)} scripts checked)")
