"""One headless qemu of the ISO, shared by the flywheel and the holdout judge.

Serial is a socket the harness writes shell commands to. The monitor socket
injects PS/2 keys and takes screendumps. KVM when it is usable, unless
BOOT_TEST_ACCEL is set (CI forces tcg).
"""

import os
import re
import socket
import subprocess
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def accel():
    forced = os.environ.get("BOOT_TEST_ACCEL", "").strip()
    if forced:
        return forced
    if os.access("/dev/kvm", os.W_OK):
        return "kvm"
    return "tcg"


def write_all(sock, data, timeout):
    """Send every byte, or raise TimeoutError.

    A wedged guest stops draining the UART. `sendall` with no timeout then
    blocks for as long as the socket buffer stays full. `timeout` is seconds
    for this write, not a budget for the whole listing.
    """
    if timeout is None or timeout <= 0:
        raise TimeoutError("serial write needs a positive timeout")
    sock.settimeout(timeout)
    try:
        sock.sendall(data)
    except socket.timeout as exc:
        raise TimeoutError("serial write timed out") from exc


class GuestVM:
    def __init__(self, iso, mem="512M", send_timeout=30):
        if not os.path.exists(iso):
            raise SystemExit(f"missing {iso}; run make iso")
        self.send_timeout = send_timeout
        self.tmp = tempfile.TemporaryDirectory(prefix="guestvm-")
        self.ser_path = os.path.join(self.tmp.name, "ser.sock")
        self.mon_path = os.path.join(self.tmp.name, "mon.sock")
        acc = accel()
        self.proc = subprocess.Popen(
            ["qemu-system-x86_64", "-machine", f"q35,accel={acc}", "-cpu", "qemu64",
             "-m", mem, "-cdrom", iso, "-vga", "std", "-display", "none", "-nic", "none",
             "-no-reboot",
             "-chardev", f"socket,id=ser,path={self.ser_path},server=on,wait=on",
             "-serial", "chardev:ser",
             "-monitor", f"unix:{self.mon_path},server,nowait"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.ser = self._connect(self.ser_path, 20)
        self.mon = self._connect(self.mon_path, 10)
        self._until(self.mon, "(qemu)", 5)
        self._until(self.ser, "llm-unikernel> ", 60)

    def _connect(self, path, tries_s):
        deadline = time.time() + tries_s
        last = None
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise SystemExit(f"qemu exited {self.proc.returncode} before {path} connected")
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(path)
                return s
            except OSError as exc:
                last = exc
                time.sleep(0.05)
        raise SystemExit(f"socket {path} never came up: {last}")

    def _send(self, sock, data):
        """Bound the write. A short read timeout must not be left on the socket,
        and a missing timeout must not wait forever when the guest stops reading."""
        write_all(sock, data, self.send_timeout)

    def _until(self, sock, needle, timeout):
        data = b""
        end = time.time() + timeout
        want = needle.encode()
        while want not in data:
            sock.settimeout(max(0.05, min(1.0, end - time.time())))
            try:
                chunk = sock.recv(1 << 16)
            except socket.timeout:
                if time.time() > end:
                    raise TimeoutError(data.decode(errors="replace")[-800:])
                continue
            if not chunk:
                raise EOFError(data.decode(errors="replace")[-800:])
            data += chunk
        return data

    def cmd(self, line, timeout=30):
        self._send(self.ser, line.encode() + b"\r")
        return self._until(self.ser, "llm-unikernel> ", timeout).decode(errors="replace")

    def _drain(self):
        """Drop bytes already queued, so a stale prompt cannot end the next wait."""
        self.ser.settimeout(0.05)
        try:
            while self.ser.recv(1 << 16):
                pass
        except socket.timeout:
            pass

    def _send_paced(self, data):
        """8 bytes, then 8 ms. A 16550 FIFO is 16 bytes. On a slow TCG runner
        the guest may not drain it inside 2 ms, and qemu drops the overrun."""
        for i in range(0, len(data), 8):
            self._send(self.ser, data[i:i + 8])
            time.sleep(0.008)

    def load(self, listing):
        # guest_load_user counts every CR-terminated line, including the empty
        # one split() leaves when the text ends in "\n". The two lengths match,
        # so a good load is not retried.
        lines = listing.split("\n")
        text = ""
        for _ in range(3):
            self._drain()
            self._send_paced(b"load\r")
            time.sleep(0.05)
            for line in lines:
                if line.endswith("\r"):
                    line = line[:-1]
                self._send_paced(line.encode() + b"\r")
            self._send_paced(b".end\r")
            text = self._until(self.ser, "llm-unikernel> ", 90).decode(errors="replace")
            got = re.search(r"loaded\s+(\d+) lines", text)
            if got and int(got.group(1)) == len(lines):
                return text
        return text

    def run_line(self, command, timeout=60):
        """Run program user. Returns the serial text through the next prompt.

        A guest that actually runs prints guest-exit and waits for a key.
        An assemble error returns to the prompt immediately.
        """
        self._send(self.ser, command.encode() + b"\r")
        data = b""
        end = time.time() + timeout
        dismissed = False
        while b"llm-unikernel> " not in data:
            self.ser.settimeout(max(0.05, min(1.0, end - time.time())))
            try:
                chunk = self.ser.recv(1 << 16)
            except socket.timeout:
                if time.time() > end:
                    raise TimeoutError(data.decode(errors="replace")[-800:])
                continue
            if not chunk:
                raise EOFError(data.decode(errors="replace")[-800:])
            data += chunk
            if b"guest-exit: press a key" in data and not dismissed:
                self.sendkey("spc")
                dismissed = True
        return data.decode(errors="replace")

    def run(self, frames=0, timeout=60):
        """Run program user. Returns the serial text through the next prompt.

        A guest that actually runs prints guest-exit and waits for a key.
        An assemble error returns to the prompt immediately.
        """
        if frames:
            return self.run_line(f"runframes {frames} user", timeout)
        return self.run_line("run user", timeout)

    def run_builtin(self, name, frames=0, timeout=60):
        """Run a program already linked into the image. No UART listing."""
        if frames:
            return self.run_line(f"runframes {frames} {name}", timeout)
        if name == "pong":
            return self.run_line("pong", timeout)
        return self.run_line(f"run {name}", timeout)

    def start_run(self):
        """Begin `run user` and return control while the guest is on screen."""
        self._send(self.ser, b"run user\r")

    def start_builtin(self, name):
        if name == "pong":
            self._send(self.ser, b"pong\r")
        else:
            self._send(self.ser, f"run {name}\r".encode())

    def pump(self, seconds):
        """Read serial for up to `seconds`, stopping early on guest-exit or the prompt."""
        data = b""
        end = time.time() + seconds
        while time.time() < end:
            if b"guest-exit: press a key" in data or b"llm-unikernel> " in data:
                break
            self.ser.settimeout(max(0.05, min(0.3, end - time.time())))
            try:
                chunk = self.ser.recv(1 << 16)
            except socket.timeout:
                continue
            if not chunk:
                break
            data += chunk
        return data

    def release(self, already=b"", timeout=20):
        """Serial bytes already read, plus the rest through the next prompt.

        If the guest is sitting on `guest-exit`, press space once so the
        shell prints the report. Do not press it twice.
        """
        data = already if isinstance(already, (bytes, bytearray)) else already.encode()
        if b"guest-exit: press a key" in data and b"llm-unikernel> " not in data:
            self.sendkey("spc")
        if b"llm-unikernel> " not in data:
            data += self._until(self.ser, "llm-unikernel> ", timeout)
        return data.decode(errors="replace")

    def sendkey(self, key):
        self._send(self.mon, f"sendkey {key}\n".encode())
        self._until(self.mon, "(qemu)", 10)

    def screendump(self):
        path = os.path.join(self.tmp.name, "shot.ppm")
        if os.path.exists(path):
            os.remove(path)
        self._send(self.mon, f"screendump {path}\n".encode())
        self._until(self.mon, "(qemu)", 10)
        deadline = time.time() + 2
        while time.time() < deadline:
            if os.path.exists(path) and os.path.getsize(path) > 32:
                break
            time.sleep(0.02)
        time.sleep(0.05)
        return read_ppm(path)

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)
        self.tmp.cleanup()


def read_ppm(path):
    with open(path, "rb") as f:
        magic = f.readline().strip()
        if magic != b"P6":
            raise SystemExit(f"screendump is {magic!r}, expected P6")
        line = f.readline()
        while line.startswith(b"#"):
            line = f.readline()
        w, h = (int(x) for x in line.split())
        maxv = int(f.readline())
        if maxv != 255:
            raise SystemExit(f"unexpected ppm max {maxv}")
        raw = f.read()
    if len(raw) < w * h * 3:
        raise SystemExit(f"short ppm: {len(raw)} for {w}x{h}")
    return w, h, raw[:w * h * 3]
