#!/usr/bin/env python3
"""Run one program in a box: its own file system view, its own processes and no network except chosen addresses.

Two layers, both without root:
  1. This file, run as a helper, enters a new network namespace. It opens the allowed addresses there and passes the
     listening sockets back to the harness, which forwards each one to a single fixed destination.
  2. bubblewrap (`bwrap`) then builds the file system view and starts the program.

The program reaches a model service under its real name: /etc/hosts points that name at a loopback address inside the
box. Encryption stays end to end, and the program needs no proxy support. Linux only."""

import ctypes
import fcntl
import glob
import os
import pathlib
import shutil
import socket
import struct
import subprocess
import sys
import threading

MOUNT = "/work"  # where the agent sees its folder
HOME = "/home/akol"
JUDGE_PORT = 8800  # the judge's address inside the box is 127.0.0.1:8800
ETC = "ssl ca-certificates pki crypto-policies alternatives ld.so.cache ld.so.conf ld.so.conf.d nsswitch.conf localtime"
GPU = "nvidiactl nvidia-uvm nvidia-uvm-tools nvidia-caps"
PROFILERS = "nsys nsys-ui ncu ncu-ui nvprof perf"


def forward(listener, destination):
    """Send every connection made to `listener` to `destination`, for as long as the harness runs."""

    def pump(a, b):
        try:
            while data := a.recv(65536):
                b.sendall(data)
        except OSError:
            pass
        for s, how in ((b, socket.SHUT_WR), (a, socket.SHUT_RD)):
            try:
                s.shutdown(how)
            except OSError:
                pass

    def serve(inside):
        with inside:
            try:
                outside = socket.create_connection(destination, timeout=30)
            except OSError:
                return
            with outside:
                outside.settimeout(None)
                back = threading.Thread(target=pump, args=(outside, inside), daemon=True)
                back.start()
                pump(inside, outside)
                back.join()

    def accept():
        while True:
            try:
                connection, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=serve, args=(connection,), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()


def bwrap_command(command, path, work, home, etc, read_only=(), hide=(), gpu=True):
    """The bubblewrap command line. Anything not listed here does not exist inside the box."""
    out = [
        shutil.which("bwrap") or "bwrap",
        "--unshare-user",
        "--uid",
        "1000",
        "--gid",
        "1000",
        "--unshare-pid",
        "--unshare-ipc",
    ]
    out += ["--unshare-uts", "--hostname", "akol", "--die-with-parent", "--new-session"]
    out += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--ro-bind-try", "/sys", "/sys"]
    out += ["--ro-bind", "/usr", "/usr"]
    for name in ("bin", "sbin", "lib", "lib64"):  # links into /usr on current systems
        top = pathlib.Path("/") / name
        if top.is_symlink():
            out += ["--symlink", os.readlink(top), str(top)]
        elif top.exists():
            out += ["--ro-bind", str(top), str(top)]
    for name in ETC.split():
        out += ["--ro-bind-try", f"/etc/{name}", f"/etc/{name}"]
    for name in ("hosts", "passwd", "group"):
        out += ["--ro-bind", str(etc / name), f"/etc/{name}"]
    if gpu:
        cards = [pathlib.Path(p).name for p in glob.glob("/dev/nvidia[0-9]*")]
        for name in [*cards, *GPU.split()]:
            out += ["--dev-bind-try", f"/dev/{name}", f"/dev/{name}"]
    for folder in dict.fromkeys(str(p) for p in read_only):
        if folder != "/usr" and not folder.startswith("/usr/"):
            out += ["--ro-bind", folder, folder]
    for folder in hide:
        out += ["--tmpfs", str(folder)]
    covered = tuple(f"{p}/" for p in hide)
    for name in PROFILERS.split():  # every copy on the box's PATH becomes an empty file
        for place in path.split(":"):
            real = os.path.realpath(os.path.join(place, name))
            if os.path.isfile(real) and not real.startswith(covered):
                if any(real.startswith(f"{p}/") for p in ("/usr", *read_only)):
                    out += ["--ro-bind", "/dev/null", real]
    out += ["--bind", str(work), MOUNT, "--bind", str(home), HOME, "--chdir", MOUNT]
    return out + ["--", *command]


def start(
    command, env, folder, judge_port, hosts=(), read_only=(), hide=(), stdout=None, stderr=None
):
    """Start `command` in the box. `folder` holds work/ and home/; `hosts` are model services as (name, port)."""
    etc = folder / "etc"
    etc.mkdir(exist_ok=True)
    addresses = [(("127.0.0.1", JUDGE_PORT), ("127.0.0.1", judge_port))]
    names = ["127.0.0.1 localhost akol"]
    for i, (name, port) in enumerate(hosts):
        addresses.append(((f"127.0.0.{i + 2}", port), (name, port)))
        names.append(f"127.0.0.{i + 2} {name}")
    (etc / "hosts").write_text("\n".join(names) + "\n")
    (etc / "passwd").write_text(f"akol:x:1000:1000::{HOME}:/bin/bash\n")
    (etc / "group").write_text("akol:x:1000:\n")
    boxed = bwrap_command(
        command, env["PATH"], folder / "work", folder / "home", etc, read_only, hide
    )
    ours, theirs = socket.socketpair()
    listen = ",".join(f"{a}:{p}" for (a, p), _ in addresses)
    process = subprocess.Popen(
        [sys.executable, __file__, str(theirs.fileno()), listen, *boxed],
        stdin=subprocess.DEVNULL,
        stdout=stdout,
        stderr=stderr,
        env={**env, "HOME": HOME, "USER": "akol"},  # nothing from the harness's own environment
        pass_fds=[theirs.fileno()],
        start_new_session=True,
    )
    theirs.close()
    with ours:
        _, descriptors, _, _ = socket.recv_fds(ours, 16, len(addresses))
    if len(descriptors) != len(addresses):
        process.wait()
        raise RuntimeError(
            "the box did not start (see the error above or the session's stderr.log). On Ubuntu 24.04, unprivileged "
            "namespaces are off by default: sudo sysctl kernel.apparmor_restrict_unprivileged_userns=0"
        )
    listeners = [socket.socket(fileno=d) for d in descriptors]
    for listener, (_, destination) in zip(listeners, addresses, strict=True):
        forward(listener, destination)
    return process, listeners


def helper(descriptor, listen, command):
    """Runs in the child: new user and network namespace, loopback up, sockets handed over, then bubblewrap."""
    uid, gid = os.getuid(), os.getgid()
    os.unshare(os.CLONE_NEWUSER | os.CLONE_NEWNET)
    pathlib.Path("/proc/self/setgroups").write_text("deny")
    pathlib.Path("/proc/self/uid_map").write_text(f"0 {uid} 1")
    pathlib.Path("/proc/self/gid_map").write_text(f"0 {gid} 1")
    with socket.socket() as s:  # `ip link set lo up`
        request = struct.pack("16sh14x", b"lo", 0)
        flags = struct.unpack("16sh14x", fcntl.ioctl(s, 0x8913, request))[1]
        fcntl.ioctl(s, 0x8914, struct.pack("16sh14x", b"lo", flags | 1))
    sockets = []
    for item in listen.split(","):
        address, port = item.split(":")
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((address, int(port)))
        s.listen(64)
        sockets.append(s)
    with socket.socket(fileno=descriptor) as channel:
        socket.send_fds(channel, [b"ok"], [s.fileno() for s in sockets])
    for s in sockets:
        s.close()
    ctypes.CDLL(None).prctl(1, 9)  # end with the harness
    os.execvp(command[0], command)


if __name__ == "__main__":
    helper(int(sys.argv[1]), sys.argv[2], sys.argv[3:])
