"""Run one submitted script in a fresh, networkless Windows AppContainer."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import ctypes as c
from ctypes import wintypes as w
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import threading
from time import monotonic, sleep
import uuid


_copies = {}
_lock = threading.Lock()


def _grant(folder, sid, rights):
    # Only invocations on private scratch directories are allowed.
    icacls = Path(os.environ["SystemRoot"]) / "System32/icacls.exe"
    subprocess.run([str(icacls), str(folder), "/grant", f"*{sid}:(OI)(CI){rights}", "/L"],
                   check=True, capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)


def _runtime(python):
    """Copy the trusted worker once per host process, without changing host ACLs."""
    python = Path(python).resolve(strict=True)
    with _lock:
        if python not in _copies:
            venv = python.parent.parent
            cfg = venv / "pyvenv.cfg"
            settings = {}
            if python.parent.name.lower() == "scripts" and cfg.is_file():
                for line in cfg.read_text(encoding="utf8").splitlines():
                    k, _, v = line.partition("=")
                    settings[k.strip().lower()] = v.strip()
            base = Path(settings.get("home", python.parent))
            tmp = tempfile.TemporaryDirectory(prefix="wwtp_runtime_")
            dst = Path(tmp.name)
            _grant(dst, "S-1-15-2-1", "RX")  # ALL APPLICATION PACKAGES, read and execute only.
            for src in [base / "python.exe", *base.glob("*.dll")]:
                shutil.copyfile(src, dst / src.name)
            # Conda keeps the ctypes dependency outside the Python DLL directory.
            for src in (base / "Library/bin").glob("ffi*.dll"):
                shutil.copyfile(src, dst / src.name)
            skip = shutil.ignore_patterns("__pycache__", ".env*", "*.pyc")

            def ignore(folder, names):
                omitted = skip(folder, names)
                if (Path(folder) == base / "Lib" and settings
                        and settings.get("include-system-site-packages", "false").lower() != "true"):
                    omitted.add("site-packages")
                return omitted

            for directory in ("Lib", "DLLs"):
                shutil.copytree(base / directory, dst / directory, ignore=ignore,
                                copy_function=shutil.copyfile)
            if settings:
                site = Path("Lib/site-packages")
                shutil.copytree(venv / site, dst / site, ignore=skip, dirs_exist_ok=True,
                                copy_function=shutil.copyfile)
            _copies[python] = tmp
        return Path(_copies[python].name) / "python.exe"


class _Capabilities(c.Structure):
    _fields_ = [("sid", w.LPVOID), ("capabilities", w.LPVOID), ("count", w.DWORD),
                ("reserved", w.DWORD)]


class _Startup(c.Structure):
    # STARTUPINFOEXW. The unused display/window attributes are zeroed.
    _fields_ = [("cb", w.DWORD), ("strings", w.LPVOID * 3), ("window", w.DWORD * 7),
                ("flags", w.DWORD), ("show", w.WORD), ("reserved", w.WORD),
                ("buffer", w.LPVOID), ("handles", w.HANDLE * 3), ("attributes", w.LPVOID)]


class _Process(c.Structure):
    _fields_ = [("process", w.HANDLE), ("thread", w.HANDLE), ("pid", w.DWORD), ("tid", w.DWORD)]


class _Limits(c.Structure):
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    _fields_ = [("times", c.c_int64 * 2), ("flags", w.DWORD), ("working_set", c.c_size_t * 2),
                ("active", w.DWORD), ("affinity", c.c_size_t), ("classes", w.DWORD * 2),
                ("io", c.c_uint64 * 6), ("memory", c.c_size_t * 4)]


class _Accounting(c.Structure):
    _fields_ = [("times", c.c_int64 * 4), ("faults", w.DWORD), ("total", w.DWORD),
                ("active", w.DWORD), ("terminated", w.DWORD)]


def _check(ok):
    if not ok:
        raise c.WinError(c.get_last_error())


@contextmanager
def _profile():
    ue = c.WinDLL("userenv", use_last_error=True)
    adv = c.WinDLL("advapi32", use_last_error=True)
    name = "WWTP-" + uuid.uuid4().hex
    sid = w.LPVOID()
    hr = ue.CreateAppContainerProfile(name, name, name, None, 0, c.byref(sid))
    if hr:
        raise c.WinError(hr)
    try:
        text = w.LPWSTR()
        _check(adv.ConvertSidToStringSidW(sid, c.byref(text)))
        try:
            yield _Capabilities(sid), text.value
        finally:
            c.windll.kernel32.LocalFree(text)
    finally:
        adv.FreeSid(sid)
        hr = ue.DeleteAppContainerProfile(name)
        if hr:
            raise c.WinError(hr)


def _launch(cmd, cwd, timeout, capabilities, exchange):
    import msvcrt
    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = w.HANDLE
    with ExitStack() as stack:
        if exchange:
            def pipe():
                r, w = os.pipe()
                return (stack.enter_context(os.fdopen(r, "rb")),
                        stack.enter_context(os.fdopen(w, "wb", buffering=0)))

            stdin, send = pipe()
            receive, stdout = pipe()
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        else:
            stdin = stack.enter_context(open(os.devnull, "rb"))
            stdout = stack.enter_context(tempfile.TemporaryFile())
        stderr = stack.enter_context(tempfile.TemporaryFile())
        handles = (w.HANDLE * 3)(*(msvcrt.get_osfhandle(f.fileno()) for f in (stdin, stdout, stderr)))
        for h in handles:
            os.set_handle_inheritable(h, True)
        job = w.HANDLE(kernel.CreateJobObjectW(None, None))
        _check(job)
        stack.callback(kernel.CloseHandle, job)
        limits = _Limits(flags=0x2000)  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        _check(kernel.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits)))
        # CreateProcess atomically assigns the token, handle whitelist and job.
        attrs = [(0x20009, capabilities), (0x20002, handles), (0x2000D, job)]
        size = c.c_size_t()
        kernel.InitializeProcThreadAttributeList(None, len(attrs), 0, c.byref(size))
        buf = c.create_string_buffer(size.value)
        _check(kernel.InitializeProcThreadAttributeList(buf, len(attrs), 0, c.byref(size)))
        stack.callback(kernel.DeleteProcThreadAttributeList, buf)
        for key, value in attrs:
            _check(kernel.UpdateProcThreadAttribute(buf, 0, key, c.byref(value), c.sizeof(value), None, None))
        si = _Startup(cb=c.sizeof(_Startup), flags=0x100, handles=handles, attributes=c.addressof(buf))
        pi = _Process()
        root = os.environ["SystemRoot"]
        env = dict(SystemRoot=root, WINDIR=root, PATH=f"{Path(cmd[0]).parent};{root}\\System32",
                   TEMP=cwd, TMP=cwd, HOME=cwd, USERPROFILE=cwd, APPDATA=cwd, LOCALAPPDATA=cwd,
                   PYTHONNOUSERSITE=1, PYTHONPATH=cwd, PYTHONHASHSEED=42, OMP_NUM_THREADS=1,
                   OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, NUMEXPR_NUM_THREADS=1)
        block = c.create_unicode_buffer("".join(f"{k}={env[k]}\0" for k in sorted(env, key=str.upper)))
        line = c.create_unicode_buffer(subprocess.list2cmdline(cmd))
        flags = subprocess.CREATE_NO_WINDOW | 0x80000 | 0x400
        _check(kernel.CreateProcessW(cmd[0], line, None, None, True, flags, block, str(cwd),
                                     c.byref(si), c.byref(pi)))
        proc = w.HANDLE(pi.process)
        stack.callback(kernel.CloseHandle, proc)
        kernel.CloseHandle(w.HANDLE(pi.thread))
        for h in handles:
            os.set_handle_inheritable(h, False)
        if exchange:
            stdin.close()
            stdout.close()

            def communicate():
                with send, receive:
                    exchange(send, receive)

            transfer = pool.submit(communicate)
        wait = kernel.WaitForSingleObject(proc, int(timeout * 1000))
        _check(kernel.TerminateJobObject(job, 1))
        accounting = _Accounting()
        deadline = monotonic() + 5
        while True:
            _check(kernel.QueryInformationJobObject(job, 1, c.byref(accounting), c.sizeof(accounting), None))
            if not accounting.active:
                break
            if monotonic() >= deadline:
                raise RuntimeError("AppContainer processes did not exit")
            sleep(.01)
        if wait == 258:
            raise subprocess.TimeoutExpired(cmd, timeout)
        _check(wait == 0)
        rc = w.DWORD()
        _check(kernel.GetExitCodeProcess(proc, c.byref(rc)))

        def read(f):
            f.seek(0)
            return f.read(65536).decode("utf8", "replace").replace("\r\n", "\n")

        if exchange and not rc.value:
            transfer.result()
        return subprocess.CompletedProcess(cmd, rc.value, "" if exchange else read(stdout), read(stderr))


def _validate(folder):
    for path in folder.rglob("*"):
        info = path.lstat()
        if (info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or stat.S_ISREG(info.st_mode) and info.st_nlink != 1):
            raise ValueError("The isolated workspace must not contain links")


def run_python(python: str, cwd: Path, entry: str, timeout: float, *, exchange=None):
    """Run a Python entry point in a caller-owned, disposable scratch directory."""
    if os.name != "nt":
        raise OSError("A Windows AppContainer is required")
    cwd = cwd.resolve(strict=True)
    temp = Path(tempfile.gettempdir()).resolve()
    if (cwd == temp or not cwd.is_relative_to(temp) or Path(entry).is_absolute()
            or entry.startswith("-") or not (cwd / entry).resolve(strict=True).is_relative_to(cwd)):
        raise ValueError("Expected a private temporary workspace and a local entry file")
    if not 0 < timeout < 4_294_967:
        raise ValueError("The process must have a finite, positive timeout")
    _validate(cwd)
    cmd = [str(_runtime(python)), "-B", "-X", "utf8", entry]
    with _profile() as (capabilities, sid):
        _grant(cwd, sid, "M")
        result = _launch(cmd, cwd, timeout, capabilities, exchange)
        _validate(cwd)
        return result
