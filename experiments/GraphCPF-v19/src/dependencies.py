"""Content hashes of the interpreter, transitive distributions and native runtime."""
from importlib import metadata, util
from importlib.machinery import SourcelessFileLoader
import os
from pathlib import Path
import re
import sys
import tempfile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from config import ROOT, require
from storage import digest, encode, sha

MODULES = {'torch': 'torch', 'numpy': 'numpy', 'scipy': 'scipy', 'scikit-learn': 'sklearn',
           'threadpoolctl': 'threadpoolctl', 'joblib': 'joblib', 'packaging': 'packaging'}
DRIVER = Path('/usr/lib/x86_64-linux-gnu')
CRITICAL = re.compile(r'lib(?:cuda|cu(?:blas|solver|sparse|dnn|fft|rand|file|pti)|nv|nccl|torch|c10|'
                      r'.*blas|.*lapack|gfortran|quadmath|gomp|omp|mkl|stdc\+\+|gcc_s|seccomp|m\.)')


CACHE_PREFIX = '/dev/null/graphcpf-v19'
# Torch's distributed.nn instantiator emits this deterministic template on AdamW import.
REMOTE = '_remote_module_non_scriptable'
REMOTE_SHA = '8205b16956fb264841ecd8644784a0d157f87df79b17c16825dc1163433ce5d8'


def cache_policy():
    require(sys.flags.dont_write_bytecode and sys.dont_write_bytecode
            and sys.pycache_prefix == os.environ.get('PYTHONPYCACHEPREFIX') == CACHE_PREFIX
            and Path('/dev/null').is_char_device(), 'unsafe bytecode cache policy')


def dependencies():
    cache_policy()
    roots = (Path(sys.prefix).resolve(), Path(os.environ['DEPS']).resolve())
    require(not any(os.getenv(k) for k in ('LD_PRELOAD', 'LD_AUDIT', 'LD_LIBRARY_PATH')),
            'dynamic loader override')
    binary = Path(sys.executable).resolve(strict=True)
    require(Path(os.environ['PY']).resolve(strict=True) == binary, 'unexpected interpreter')
    packages, native, origins, sources = {}, {}, {}, {}
    queue = list(MODULES)
    while queue:
        name = canonicalize_name(queue.pop())
        if name in packages:
            continue
        dist = metadata.distribution(name)
        for req in map(Requirement, dist.requires or []):
            if req.marker is None or req.marker.evaluate():
                queue.append(req.name)
        hashes = {}
        for item in dist.files or ():
            if '..' in item.parts or not (item.suffix == '.py' or '.so' in item.name or item.name == 'METADATA'):
                continue
            # Conda may omit setuptools test and documentation entries listed in RECORD.
            if name == "setuptools" and not Path(dist.locate_file(item)).exists():
                hashes[str(item)] = "ABSENT"
                continue
            path = Path(dist.locate_file(item)).resolve(strict=True)
            require(any(path.is_relative_to(root) for root in roots), 'foreign dependency')
            value = hashes[str(path)] = digest(path)
            if '.so' in path.name:
                native[str(path)] = value
            elif path.suffix == '.py':
                sources[str(path)] = value
        require(hashes, f'missing distribution files {name}')
        packages[name] = [dist.version, sha(encode(hashes))]
        if name in MODULES:
            module = MODULES[name]
            origin = Path(util.find_spec(module).origin).resolve(strict=True)
            require(str(origin) in hashes, f'{module} import shadowed')
            origins[module] = str(origin)
    for name in ('nvidia-cuda-runtime-cu12', 'nvidia-cublas-cu12', 'nvidia-cusolver-cu12',
                 'nvidia-cudnn-cu12', 'nvidia-cusparse-cu12'):
        require(name in packages, f'unresolved CUDA dependency {name}')
    stdlib = roots[0] / 'lib' / f'python{sys.version_info.major}.{sys.version_info.minor}'
    for base, dirs, names in os.walk(stdlib):
        dirs[:] = [d for d in dirs if d not in ('site-packages', '__pycache__')]
        for name in names:
            if name.endswith(('.py', '.so')):
                path = (Path(base) / name).resolve(strict=True)
                require(path.is_relative_to(stdlib), 'foreign standard library')
                inventory = sources if name.endswith('.py') else native
                inventory[str(path)] = digest(path)
    for path in (ROOT / 'src').glob('*.py'):
        sources[str(path)] = digest(path)
    native[str(binary)] = digest(binary)
    for base in (DRIVER, roots[0] / 'lib'):
        for lib in sorted(base.glob('lib*.so*')):
            if (base != DRIVER or CRITICAL.match(lib.name)) and lib.is_file():
                path = lib.resolve(strict=True)
                if str(path) not in native:
                    native[str(path)] = digest(path)
    return dict(python=[sys.version, str(binary), digest(binary)], packages=packages,
                roots=list(map(str, roots)), origins=origins, native=native, sources=sources,
                driver=Path('/proc/driver/nvidia/version').read_text().strip())


def check_modules(deps):
    checked, extensions = set(), set()
    roots = (*map(Path, deps['roots']), ROOT / 'src')
    for name, module in list(sys.modules.items()):
        if module is None:
            continue
        attrs = vars(module)
        spec = attrs.get('__spec__')
        origin = getattr(spec, 'origin', None)
        file = attrs.get('__file__')
        require(not isinstance(attrs.get('__loader__'), SourcelessFileLoader)
                and not isinstance(getattr(spec, 'loader', None), SourcelessFileLoader)
                and not any(str(p).endswith(('.pyc', '.pyo')) for p in (file, origin)),
                f'unregistered bytecode {name}')
        if origin not in (None, 'built-in', 'frozen'):
            require(file == origin, f'module origin mismatch {name}')
        if not file:
            require(name not in deps['origins'], f'missing import origin {name}')
            continue
        path = Path(file).resolve(strict=True)
        key = str(path)
        if name != REMOTE:
            require(any(path.is_relative_to(root) for root in roots), f'unregistered module root {name}')
        if name in deps['origins']:
            require(key == deps['origins'][name], f'changed import origin {name}')
        if key in checked:
            continue
        if name == REMOTE:
            inst = sys.modules['torch.distributed.nn.jit.instantiator']
            require(path == Path(inst.INSTANTIATED_TEMPLATE_DIR_PATH) / (REMOTE + '.py')
                    and path.parent.parent == Path(tempfile.gettempdir()).resolve()
                    and digest(path) == REMOTE_SHA, 'unexpected generated Torch module')
        elif key in deps['native']:
            extensions.add(key)
        else:
            require(key in deps['sources'] and digest(path) == deps['sources'][key],
                    f'unregistered module or changed source {name} {path}')
        checked.add(key)
    return extensions


def verify_loaded(deps):
    cache_policy()
    prefix, extra = map(Path, deps['roots'])
    require(prefix == Path(sys.prefix).resolve() and extra == Path(os.environ['DEPS']).resolve(),
            'dependency root mismatch')
    extensions = check_modules(deps)
    native = deps['native']
    binary = Path(sys.executable).resolve(strict=True)
    require(str(binary) == deps['python'][1] and binary.samefile('/proc/self/exe'),
            'changed executable')
    # Overlayfs may expose the lower device number. Bind the VMA inode to a
    # canonical registered file, then read and hash that file once per call.
    aliases = {}
    for name in native:
        path = Path(name)
        if path.is_relative_to(prefix):
            aliases.setdefault(path.stat().st_ino, set()).add(path)
    loaded = set()
    maps = Path('/proc/self/maps').read_text().splitlines()
    mappings = {(fields[5], int(fields[4])) for line in maps
                if len(fields := line.split(None, 5)) == 6 and fields[5].startswith('/')
                and ('x' in fields[1] or '.so' in Path(fields[5]).name)}
    for raw, inode in sorted(mappings):
        path = Path(raw)
        # Conda hardlinks can be named after a package-cache entry or an
        # unlinked installer dentry. Never read bytes from the package cache.
        if raw == '/ (deleted)' or (raw.endswith(' (deleted)') and path.parent == prefix / '.condatmp'):
            options = aliases.get(inode, set())
            require(len(options) == 1, f'unresolved installer mapping {raw}')
            path, = options
        elif path.is_relative_to(prefix.parent.parent / 'pkgs'):
            options = [p for p in aliases.get(inode, ()) if p.name == path.name and p.samefile(path)]
            require(len(options) == 1, f'unregistered Conda alias {path}')
            path, = options
        elif path.is_relative_to(DRIVER) and not CRITICAL.match(path.name):
            continue
        elif path.is_relative_to('/dev') and '.so' not in path.name:
            continue
        key = str(path)
        require(key in native and path.resolve(strict=True) == path and path.stat().st_ino == inode,
                f'unregistered loaded library {path}')
        if key not in loaded:
            require(digest(path) == native[key], f'changed native digest {path}')
            loaded.add(key)
    require(str(binary) in loaded and extensions <= loaded, f'unmapped extension {extensions - loaded}')
    return sorted(loaded)
