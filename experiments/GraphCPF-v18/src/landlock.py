"""Single-thread Linux x86-64 role sandbox with explicit ABI 1 truncation protection."""
import ctypes as c
import errno
import fcntl
import os
import platform
import stat
import sys
from pathlib import Path

CREATE, ADD, RESTRICT = 444, 445, 446
READ_FILE, READ_DIR, WRITE_FILE = 4, 8, 2
MAKE_REG, MAKE_DIR = 1 << 8, 1 << 7
LIBC = c.CDLL(None, use_errno=True)


class Rule(c.Structure):
    _pack_ = 1
    _fields_ = [('access', c.c_uint64), ('fd', c.c_int32)]


class Comparison(c.Structure):
    _fields_ = [('arg', c.c_uint), ('op', c.c_uint), ('mask', c.c_uint64), ('value', c.c_uint64)]


def checked(ret):
    if ret < 0:
        code = c.get_errno()
        raise OSError(code, os.strerror(code))
    return ret


def abi():
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise RuntimeError('Linux x86_64 required')
    return checked(LIBC.syscall(CREATE, 0, 0, 1))


def single_thread():
    status = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines())
    if int(status['Threads']) != 1:
        raise RuntimeError('Landlock requires single-thread startup')
    if int(status['CapEff'], 16) & (1 << 21):
        raise RuntimeError('CAP_SYS_ADMIN must be dropped before running')
    return status['CapEff'].strip()


def audit_fds(log_fd=None):
    """The forkserver sends IPC pipes, never a regular input, output or directory FD."""
    for name in os.listdir('/proc/self/fd'):
        fd = int(name)
        try:
            mode = os.fstat(fd).st_mode
        except OSError as exc:
            if exc.errno == errno.EBADF:  # the closed listdir FD
                continue
            raise
        if stat.S_ISREG(mode) and fd in (0, 1, 2):
            # Keep write-only scheduler logs. Strip redirected files (including
            # read/write test capture streams) from sensitive role processes.
            if log_fd is not None and fd and fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_WRONLY:
                continue
            null = os.open('/dev/null', os.O_WRONLY if fd else os.O_RDONLY)
            try:
                os.dup2(null, fd)
            finally:
                os.close(null)
            continue
        if fd == log_fd or stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode):
            continue
        if stat.S_ISCHR(mode) and (fd <= 2 or os.readlink('/proc/self/fd/' + name) == '/dev/null'):
            continue
        raise PermissionError(f'unexpected inherited descriptor {fd}')


def protect_truncate():
    """Complement Landlock v1/v2. Reject path truncation, metadata edits and async file opens."""
    lib = c.CDLL('libseccomp.so.2', use_errno=True)
    lib.seccomp_init.restype = c.c_void_p
    ctx = c.c_void_p(lib.seccomp_init(0x7fff0000))  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError('seccomp_init')
    try:
        def reject(name, comparison=None):
            nr = lib.seccomp_syscall_resolve_name(name.encode())
            if nr < 0:
                raise RuntimeError(f'unknown system call {name}')
            rc = lib.seccomp_rule_add_array(ctx, 0x50000 | errno.EACCES, nr,
                                            int(comparison is not None),
                                            c.byref(comparison) if comparison is not None else None)
            if rc:
                raise OSError(-rc, name)

        for name in ('truncate', 'ftruncate', 'creat', 'openat2', 'io_uring_setup',
                     'open_by_handle_at', 'chmod', 'fchmod', 'fchmodat', 'chown', 'lchown',
                     'fchown', 'fchownat', 'setxattr', 'lsetxattr', 'fsetxattr', 'removexattr',
                     'lremovexattr', 'fremovexattr', 'utime', 'utimes', 'utimensat', 'futimesat',
                     'ptrace', 'process_vm_readv', 'process_vm_writev', 'pidfd_getfd'):
            reject(name)
        # WRITE_FILE covers modes 1 and 2. Modes 0 and 3 can truncate without it.
        for name, arg in [('open', 1), ('openat', 2)]:
            for mode in (os.O_RDONLY, os.O_ACCMODE):
                reject(name, Comparison(arg, 7, os.O_ACCMODE | os.O_TRUNC, mode | os.O_TRUNC))
        rc = lib.seccomp_load(ctx)
        if rc:
            raise OSError(-rc, 'seccomp_load')
    finally:
        lib.seccomp_release(ctx)


def probe_truncate(*sentinels):
    """Only for disposable synthetic files. Exercise all x86-64 open entry points."""
    count = 0
    for path in sentinels:
        name = os.fsencode(path)
        for mode in range(4):
            flags = mode | os.O_TRUNC
            how = (c.c_uint64 * 3)(flags, 0, 0)
            for args in ((2, name, flags, 0), (257, -100, name, flags, 0),
                         (437, -100, name, c.byref(how), c.sizeof(how))):
                c.set_errno(0)
                fd = LIBC.syscall(*args)
                if fd >= 0:
                    os.close(fd)
                if fd != -1 or c.get_errno() != errno.EACCES:
                    raise PermissionError(f'truncation probe failed syscall={args[0]} mode={mode}')
                count += 1
    return count


def runtime():
    return (Path(sys.prefix), Path(os.environ['DEPS']), Path(__file__).resolve().parent,
            Path('/usr/lib'), Path('/etc/ld.so.cache'), Path('/dev/urandom'),
            Path('/proc/cpuinfo'), Path('/sys/devices/system/cpu'), Path('/proc/self/status'),
            Path('/proc/self/maps'), Path('/proc/self/mountinfo'), Path('/proc/driver/nvidia/version'))


def gpu_paths(card):
    info = Path('/proc/driver/nvidia/gpus') / card['pci'][4:].lower() / 'information'
    attrs = {k: v.strip() for k, v in (s.split(':', 1) for s in info.read_text().splitlines() if ':' in s)}
    if attrs['GPU UUID'] != card['uuid']:
        raise ValueError('device identity mismatch')
    devices = [Path('/dev/nvidiactl'), Path('/dev/nvidia-uvm'),
               Path('/dev/nvidia' + str(int(attrs['Device Minor']))), Path('/dev/null')]
    if not all(p.is_char_device() for p in devices):
        raise ValueError('not NVIDIA character devices')
    read = [Path('/proc/driver/nvidia'), Path('/proc/meminfo'), Path('/proc/devices'), Path('/proc/sys/vm/mmap_min_addr'), Path('/sys/devices/system/node'),
            Path('/sys/module/nvidia')]
    # Driver 595 names a newly created helper thread via /proc/self/task/<tid>/comm.
    # Only WRITE_FILE under this process task tree is required. No global proc grant.
    devices.append(Path('/proc/self/task'))
    return [p for p in read if p.exists()], devices


def restrict(read=(), write=(), scratch=None, card=None, log_fd=None):
    single_thread()
    audit_fds(log_fd)
    if card and 'torch' in sys.modules:
        raise RuntimeError('GPU role imported torch before Landlock')
    extra, devices = gpu_paths(card) if card else ([], [])
    version = abi()
    handled = c.c_uint64((1 << min(12 + version, 15)) - 1)
    rules = checked(LIBC.syscall(CREATE, c.byref(handled), c.sizeof(handled), 0))
    try:
        for writable, paths in [(False, (*runtime(), *extra, *read)), (True, (*devices, *write)),
                                (True, [scratch] if scratch else [])]:
            for path in set(map(Path, paths)):
                if path.is_symlink() and path not in extra and path not in runtime():
                    raise PermissionError(f'symlink in role paths {path}')
                access = READ_FILE
                if path.is_dir():
                    access |= READ_DIR
                    if writable:
                        access |= MAKE_REG | MAKE_DIR
                        if path == scratch:
                            access |= (1 << 4) | (1 << 5)
                if writable:
                    access |= WRITE_FILE | ((1 << 14) if version >= 3 else 0)
                if path == Path("/proc/self/task"):
                    access = WRITE_FILE | ((1 << 14) if version >= 3 else 0)
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
                try:
                    rule = Rule(access, fd)
                    checked(LIBC.syscall(ADD, rules, 1, c.byref(rule), 0))
                finally:
                    os.close(fd)
        checked(LIBC.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
        protect_truncate()
        single_thread()
        checked(LIBC.syscall(RESTRICT, rules, 0))
    finally:
        os.close(rules)
    return version


def denied(*paths):
    """Probe open only. An unexpected success is fatal, never read any bytes."""
    for path in paths:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        except OSError as exc:
            if exc.errno != errno.EACCES:
                raise
        else:
            os.close(fd)
            raise PermissionError(f'expected Landlock EACCES for {path}')
    return len(paths)
