#!/usr/bin/env python3
"""Boot the staged EwokOS virt kernel and run the linked KUDA SIM test."""

import argparse
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ewokos", type=Path)
    parser.add_argument("output_log", type=Path)
    parser.add_argument("--memory-mib", default=1024, type=int,
                        help="must match QEMU_MEM used to build the kernel")
    args = parser.parse_args()
    os_root = args.ewokos.resolve()
    workspace = Path(__file__).resolve().parents[1]
    virt = os_root / "porting.qemu"
    with tempfile.TemporaryDirectory(prefix="kudaquant-qemu-") as tmp:
        build = Path(tmp)
        staging = build / "rootfs"
        shutil.copytree(virt / "system/build_aarch64", staging, symlinks=True)
        test = staging / "bin/kudaquant-smoke"
        subprocess.run(["bash", workspace / "kuda/scripts/build_packed_test.sh", test,
                        os_root / "system/build_aarch64/virt"], check=True)
        init = staging / "etc/init.rd"
        content = init.read_text()
        session = "@/bin/bgrun /bin/session -r -t /dev/tty0"
        if session not in content:
            raise SystemExit("Cannot locate the console session in init.rd")
        init.write_text(content.replace(session, session + " /bin/kudaquant-smoke", 1))
        image = build / "root.img"
        with image.open("wb") as disk:
            disk.truncate(128 * 1024 * 1024)
        subprocess.run(["mke2fs", "-q", "-F", "-t", "ext3", "-b", "4096", "-I", "128",
                        "-d", staging, image], check=True)
        qemu = ["qemu-system-aarch64", "-M", "virt,highmem=on,gic-version=3,accel=tcg",
                "-cpu", "max", "-smp", "4", "-m", str(args.memory_mib),
                "-display", "none", "-serial", "stdio", "-monitor", "none", "-nic", "none",
                "-kernel", virt / "kernel/kernel8.img",
                "-drive", f"file={image},format=raw,id=blk0,if=none",
                "-device", "virtio-blk-device,drive=blk0"]
        with args.output_log.open("wb") as log:
            with subprocess.Popen(qemu, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT) as guest:
                try:
                    watch_guest(guest, log)
                finally:
                    guest.terminate()
                    try:
                        guest.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        guest.kill()


def watch_guest(guest, log):
    marker = b"packed KUDA smoke: 6/6"
    tail = b""
    deadline = time.monotonic() + 90
    with selectors.DefaultSelector() as ready:
        ready.register(guest.stdout, selectors.EVENT_READ)
        while ready.select(max(0, deadline - time.monotonic())):
            chunk = os.read(guest.stdout.fileno(), 8192)
            if not chunk:
                break
            log.write(chunk)
            log.flush()
            window = tail + chunk
            if marker in window:
                print(marker.decode())
                return
            tail = window[-len(marker):]
            if time.monotonic() >= deadline:
                break
    raise SystemExit(f"EwokOS packed-operator smoke did not finish. See {log.name}")


if __name__ == "__main__":
    main()
