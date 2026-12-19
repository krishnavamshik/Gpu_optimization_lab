#!/usr/bin/env python3
"""gpulab — write CUDA / C / C++ / Python on the laptop, run it on devkit-five.

    ./gpulab.py ui                          # web page with an editor and a Run button
    ./gpulab.py run programs/vector_add.cu  # same thing from a terminal (VS Code task)
    ./gpulab.py run programs/matmul_tiled.cu --nsys -- 1024

What happens on Run:
  1. compile on the LAPTOP in a cross-compiler container (toolchain/Dockerfile:
     Ubuntu 22.04 + CUDA 12.6 for aarch64, same as the device). .cu -> nvcc,
     .cpp -> g++, .c -> gcc. Nothing is ever compiled on the devkit.
  2. copy the binary (or the .py files) to ~/gpulab/runs/<run-id>/ on the device
  3. run it there, streaming its output back live
  4. copy back every file the program wrote, then delete the remote run folder

Everything for a run lands in results/<run-id>/: log.txt, run.json, files/.

A program is one file in programs/ or one folder in programs/ (all its sources are
built into one binary; for Python the folder's main.py runs). Settings can live in
the source as comments anywhere in the file:
    // gpulab: flags -lcublas          extra compiler/linker flags
    // gpulab: args 4096 16            default program arguments
    // gpulab: timeout 300             seconds before the run is killed
    #  gpulab: main train.py           (python folders) which file to run
"""
import argparse
import codecs
import json
import os
import posixpath
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

try:
    import paramiko
except ImportError:
    sys.exit("paramiko missing — pip install paramiko")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # repo root (programs/ is shared with the Windows laptop)
PROGRAMS = os.path.join(ROOT, "programs")
RESULTS = os.path.join(HERE, "results")
CFG = json.load(open(os.path.join(HERE, "config.json")))

CUDA_SRC = (".cu",)
CXX_SRC = (".cpp", ".cc", ".cxx")
C_SRC = (".c",)
EDITABLE = CUDA_SRC + CXX_SRC + C_SRC + (".py", ".h", ".hpp", ".cuh", ".txt", ".md", ".json", ".csv", ".sh")
DIRECTIVE = re.compile(r"^\s*(?://|#)\s*gpulab:\s*(\w+)\s*(.*?)\s*$", re.M)
GR3D = re.compile(r"GR3D_FREQ (\d+)%")


# ── device ───────────────────────────────────────────────────────────────────
def device_login():
    login = json.load(open(os.path.join(HERE, "login.json")))
    return login["user"], login["password"]


def connect():
    """Password-only paramiko login, trying each configured host in turn.
    paramiko, not ssh: the lab Wi-Fi drops ssh's DSCP-marked packets."""
    user, password = device_login()
    errors = []
    for host in CFG["hosts"]:
        cli = paramiko.SSHClient()
        cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            cli.connect(host, username=user, password=password, timeout=8,
                        banner_timeout=8, auth_timeout=8, look_for_keys=False, allow_agent=False)
            cli.get_transport().set_keepalive(15)
            return cli, host
        except Exception as e:                       # noqa: BLE001 — try the next host
            errors.append(f"{host}: {e}")
            cli.close()
    raise ConnectionError("cannot reach the device — " + "; ".join(errors))


def sh(cli, cmd, timeout=30):
    _, out, err = cli.exec_command(cmd, timeout=timeout)
    rc = out.channel.recv_exit_status()
    return rc, out.read().decode("utf-8", "replace"), err.read().decode("utf-8", "replace")


# ── programs ─────────────────────────────────────────────────────────────────
def safe_path(rel):
    """Resolve a path the browser sent, refusing anything outside programs/."""
    full = os.path.realpath(os.path.join(PROGRAMS, rel))
    if full != PROGRAMS and not full.startswith(PROGRAMS + os.sep):
        raise ValueError(f"outside programs/: {rel}")
    return full


def project_of(path):
    """Running any file inside programs/<folder>/ runs the whole folder."""
    full = os.path.realpath(path if os.path.isabs(path) else os.path.join(os.getcwd(), path))
    if not os.path.exists(full):
        full = safe_path(path)
    rel = os.path.relpath(full, PROGRAMS)
    if rel.startswith(".."):
        raise ValueError(f"{path} is not inside {PROGRAMS}")
    return os.path.join(PROGRAMS, rel.split(os.sep)[0])


def project_files(project):
    if os.path.isfile(project):
        return [os.path.basename(project)]
    out = []
    for root, dirs, files in os.walk(project):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        out += [os.path.relpath(os.path.join(root, f), project) for f in files if not f.startswith(".")]
    return sorted(out)


def directives(project, files):
    base = project if os.path.isdir(project) else os.path.dirname(project)
    found = {}
    for f in files:
        if f.endswith(CUDA_SRC + CXX_SRC + C_SRC + (".py", ".h", ".hpp", ".cuh")):
            text = open(os.path.join(base, f), errors="replace").read()
            for key, value in DIRECTIVE.findall(text):
                found[key] = (found.get(key, "") + " " + value).strip() if key == "flags" else value
    return found


# ── one run ──────────────────────────────────────────────────────────────────
class Run:
    def __init__(self, target, args="", nsys=False, tegrastats=True, timeout=None):
        self.project = project_of(target)
        self.name = os.path.splitext(os.path.basename(self.project))[0]
        self.id = time.strftime("%Y%m%d-%H%M%S") + "_" + os.path.basename(self.project).replace(".", "_")
        self.dir = os.path.join(RESULTS, self.id)
        os.makedirs(self.dir)
        self.args, self.nsys, self.tegrastats, self.timeout = args, nsys, tegrastats, timeout
        self.lines = []                 # [kind, text]; kind: sys | build | out | err
        self.status = "starting"
        self.meta = {"id": self.id, "target": os.path.relpath(self.project, ROOT), "nsys": nsys}
        self.listeners = []
        self._proc = None
        self._chan = None
        self._stopped = False
        self._log = open(os.path.join(self.dir, "log.txt"), "w")

    # logging
    def log(self, kind, text):
        for line in text.rstrip("\n").split("\n"):
            line = line.rstrip("\r").split("\r")[-1]   # progress bars: keep what a terminal would show
            self.lines.append([kind, line])
            self._log.write(("## " if kind == "sys" else "") + line + "\n")
            self._log.flush()
            for cb in self.listeners:
                cb(kind, line)

    def stop(self):
        self._stopped = True
        if self._proc and self._proc.poll() is None:
            self._proc.kill()
        if self._chan:
            self._chan.close()          # closing the pty hangs up the remote process

    # the pipeline
    def execute(self):
        t0 = time.time()
        try:
            files = project_files(self.project)
            d = directives(self.project, files)
            self.args = self.args.strip() or d.get("args", "")
            self.timeout = int(self.timeout or d.get("timeout") or CFG["timeout_s"])
            kind = self.kind(files)
            self.meta.update(kind=kind, args=self.args, timeout_s=self.timeout)
            self.log("sys", f"{self.meta['target']}  [{kind}]  args: {self.args or '(none)'}")
            if kind != "python":
                self.status = "compiling"
                self.compile(kind, files, d.get("flags", ""))
            if self._stopped:
                raise InterruptedError
            self.status = "connecting"
            cli, host = connect()
            self.meta["host"] = host
            try:
                self.on_device(cli, host, kind, files, d)
            finally:
                cli.close()
            self.status = "done" if self.meta.get("exit_code") == 0 else "failed"
        except InterruptedError:
            self.status = "stopped"
        except Exception as e:                       # noqa: BLE001 — report every failure in the log
            self.status = "stopped" if self._stopped else "failed"
            self.log("err", f"{type(e).__name__}: {e}")
        self.meta.update(status=self.status, total_s=round(time.time() - t0, 2))
        self.log("sys", f"{self.status.upper()} in {self.meta['total_s']} s  ->  results/{self.id}/")
        json.dump(self.meta, open(os.path.join(self.dir, "run.json"), "w"), indent=2)
        self._log.close()

    def kind(self, files):
        ext = {os.path.splitext(f)[1] for f in files}
        if ext & set(CUDA_SRC):
            return "cuda"
        if ext & set(CXX_SRC):
            return "c++"
        if ext & set(C_SRC):
            return "c"
        if ".py" in ext:
            return "python"
        raise ValueError("nothing to run: no .cu/.cpp/.c/.py file")

    def compile(self, kind, files, flags):
        if subprocess.run(["docker", "image", "inspect", CFG["image"]], capture_output=True).returncode:
            self.log("sys", f"cross-compiler image {CFG['image']} missing — building it once (~10 min)")
            self.stream_local(["docker", "build", "-t", CFG["image"], os.path.join(HERE, "toolchain")])
        src_dir = self.project if os.path.isdir(self.project) else os.path.dirname(self.project)
        exts = CUDA_SRC + CXX_SRC + C_SRC if kind == "cuda" else CXX_SRC + C_SRC if kind == "c++" else C_SRC
        srcs = [f for f in files if f.endswith(exts)]
        out = "/out/" + self.name
        if kind == "cuda":
            cmd = ["nvcc", "-ccbin", "aarch64-linux-gnu-g++", "-target-dir", "aarch64-linux",
                   f"-arch={CFG['cuda_arch']}", "-O2", "-lineinfo", "-std=c++17"]
        elif kind == "c++":
            cmd = ["aarch64-linux-gnu-g++", "-O2", "-g", "-std=c++17", "-Wall", "-pthread"]
        else:
            cmd = ["aarch64-linux-gnu-gcc", "-O2", "-g", "-Wall", "-pthread"]
        cmd += ["-o", out] + srcs + shlex.split(flags) + ([] if kind == "cuda" else ["-lm"])
        self.meta["compile_cmd"] = " ".join(cmd)
        self.log("sys", "compile (laptop, aarch64): " + self.meta["compile_cmd"])
        t = time.time()
        rc = self.stream_local(["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}",
                                "-v", f"{src_dir}:/src:ro", "-v", f"{self.dir}:/out",
                                "-w", "/src", CFG["image"]] + cmd)
        self.meta["compile_s"] = round(time.time() - t, 2)
        if self._stopped:
            raise InterruptedError
        if rc != 0:
            raise RuntimeError(f"compile failed (rc={rc})")
        self.log("sys", f"compiled in {self.meta['compile_s']} s "
                        f"({os.path.getsize(os.path.join(self.dir, self.name)) // 1024} KB)")

    def stream_local(self, cmd):
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                      errors="replace")
        for line in self._proc.stdout:
            self.log("build", line)
        return self._proc.wait()

    def on_device(self, cli, host, kind, files, d):
        home = sh(cli, "echo $HOME")[1].strip()
        rdir = posixpath.join(home, CFG["remote_dir"], self.id)
        self.log("sys", f"device {host}: upload to {rdir}")
        sftp = cli.open_sftp()
        sh(cli, f"mkdir -p {shlex.quote(rdir)}")
        uploaded = set()
        if kind == "python":
            base = self.project if os.path.isdir(self.project) else os.path.dirname(self.project)
            for f in files:
                if posixpath.dirname(f):
                    sh(cli, f"mkdir -p {shlex.quote(posixpath.join(rdir, posixpath.dirname(f)))}")
                sftp.put(os.path.join(base, f), posixpath.join(rdir, f))
                uploaded.add(f)
            main = d.get("main") or ("main.py" if "main.py" in files else
                                     next(f for f in files if f.endswith(".py")))
            prog = f"python3 -u {shlex.quote(main)}"
        else:
            sftp.put(os.path.join(self.dir, self.name), posixpath.join(rdir, self.name))
            sftp.chmod(posixpath.join(rdir, self.name), 0o755)
            uploaded.add(self.name)
            if os.path.isdir(self.project):          # data files next to the sources go along too
                for f in files:
                    if not f.endswith(CUDA_SRC + CXX_SRC + C_SRC + (".h", ".hpp", ".cuh")):
                        if posixpath.dirname(f):
                            sh(cli, f"mkdir -p {shlex.quote(posixpath.join(rdir, posixpath.dirname(f)))}")
                        sftp.put(os.path.join(self.project, f), posixpath.join(rdir, f))
                        uploaded.add(f)
            prog = "./" + self.name
        if self.nsys:
            prog = ("nsys profile --stats=true --sample=none --cpuctxsw=none --force-overwrite=true "
                    "-o report " + prog)
        run_cmd = f"{prog} {self.args}".strip()
        self.meta["run_cmd"] = run_cmd

        gpu = self.start_tegrastats(cli) if self.tegrastats else None
        self.status = "running"
        self.log("sys", f"run: {run_cmd}   (timeout {self.timeout} s)")
        t = time.time()
        chan = self._chan = cli.get_transport().open_session()
        chan.get_pty(width=200)
        # no exec: the shell outlives the program so a crash reports as 128+signal
        # (and bash prints "Segmentation fault") instead of a bare -1
        chan.exec_command(f"cd {shlex.quote(rdir)} && export LD_LIBRARY_PATH=/usr/local/cuda/lib64:"
                          f"$LD_LIBRARY_PATH; timeout -s INT -k 5 {self.timeout} {run_cmd}; exit $?")
        dec, buf = codecs.getincrementaldecoder("utf-8")("replace"), ""
        while True:
            if chan.recv_ready():
                buf += dec.decode(chan.recv(65536))
                *done, buf = buf.split("\n")
                for line in done:
                    self.log("out", line)
            elif chan.exit_status_ready() or chan.closed:
                if not chan.recv_ready():
                    break
            else:
                time.sleep(0.02)
        if buf:
            self.log("out", buf)
        rc = chan.recv_exit_status() if not self._stopped else -1
        self._chan = None
        self.meta.update(exit_code=rc, run_s=round(time.time() - t, 3))
        if gpu:
            self.finish_tegrastats(*gpu)
        if self._stopped:                            # anything still running in the run folder
            sh(cli, f"for p in /proc/[0-9]*; do [ \"$(readlink $p/cwd)\" = {shlex.quote(rdir)} ] "
                    f"&& kill -9 ${{p#/proc/}}; done 2>/dev/null; true")
        note = "  (killed by timeout)" if rc == 124 else ""
        if rc > 128:
            try:
                note = f"  (killed by {signal.Signals(rc - 128).name})"
            except ValueError:
                pass
        if self._stopped:
            self.log("sys", f"stopped by you after {self.meta['run_s']} s")
        else:
            self.log("sys" if rc == 0 else "err", f"exit code {rc} after {self.meta['run_s']} s{note}")

        # pull back whatever the program wrote, then clean up the device
        _, listing, _ = sh(cli, f"cd {shlex.quote(rdir)} && find . -type f -printf '%P\\n'")
        new = [f for f in listing.split() if f and f not in uploaded]
        for f in new:
            local = os.path.join(self.dir, "files", f)
            os.makedirs(os.path.dirname(local), exist_ok=True)
            sftp.get(posixpath.join(rdir, f), local)
            self.log("sys", f"pulled back: files/{f} ({os.path.getsize(local) // 1024} KB)")
        self.meta["files"] = new
        sftp.close()
        sh(cli, f"rm -rf {shlex.quote(rdir)}")
        if self._stopped:
            raise InterruptedError

    # GPU load on the device while the program runs. Other programs on the box may
    # use the same GPU, so the busy % from just before the run is logged too.
    def start_tegrastats(self, cli):
        chan = cli.get_transport().open_session()
        chan.exec_command("tegrastats --interval 250")
        samples, lines, t0 = [], [], time.time()

        def reader():
            f = chan.makefile("r")
            for line in f:
                lines.append(line)
                m = GR3D.search(line)
                if m:
                    samples.append((time.time(), int(m.group(1))))
        threading.Thread(target=reader, daemon=True).start()
        time.sleep(1.0)                 # baseline before the program starts
        return chan, samples, lines, time.time(), t0

    def finish_tegrastats(self, chan, samples, lines, start, t0):
        chan.close()
        before = [p for t, p in samples if t < start]
        during = [p for t, p in samples if t >= start]
        open(os.path.join(self.dir, "tegrastats.log"), "w").writelines(lines)
        if during:
            stat = {"gpu_busy_before_pct": round(sum(before) / len(before)) if before else None,
                    "gpu_busy_avg_pct": round(sum(during) / len(during)), "gpu_busy_peak_pct": max(during),
                    "samples": len(during)}
            self.meta.update(stat)
            self.log("sys", f"GPU busy (tegrastats GR3D): {stat['gpu_busy_before_pct']}% before run, "
                            f"avg {stat['gpu_busy_avg_pct']}%, peak {stat['gpu_busy_peak_pct']}% during "
                            f"({len(during)} samples @250 ms)")


# ── web UI ───────────────────────────────────────────────────────────────────
STATE = {"current": None, "runs": {}, "device": None, "device_t": 0}
LOCK = threading.Lock()


def start_run(body):
    with LOCK:
        cur = STATE["current"]
        if cur and cur.status not in ("done", "failed", "stopped"):
            raise RuntimeError(f"already running {cur.id}")
        run = Run(safe_path(body["path"]), body.get("args", ""), bool(body.get("nsys")),
                  bool(body.get("tegrastats", True)), body.get("timeout") or None)
        STATE["current"] = STATE["runs"][run.id] = run
    threading.Thread(target=run.execute, daemon=True).start()
    return run


def run_view(rid, since):
    run = STATE["runs"].get(rid)
    if run:
        return {"id": rid, "status": run.status, "lines": run.lines[since:], "next": len(run.lines),
                "meta": run.meta}
    d = os.path.join(RESULTS, os.path.basename(rid))         # a run from an earlier session
    meta = json.load(open(os.path.join(d, "run.json"))) if os.path.exists(os.path.join(d, "run.json")) else {}
    lines = [["sys", l[3:]] if l.startswith("## ") else ["out", l]
             for l in open(os.path.join(d, "log.txt")).read().splitlines()]
    return {"id": rid, "status": meta.get("status", "?"), "lines": lines[since:], "next": len(lines), "meta": meta}


def past_runs():
    out = []
    for rid in sorted(os.listdir(RESULTS), reverse=True)[:60]:
        p = os.path.join(RESULTS, rid, "run.json")
        live = STATE["runs"].get(rid)
        if live:
            out.append({"id": rid, "status": live.status, "target": live.meta.get("target")})
        elif os.path.exists(p):
            m = json.load(open(p))
            out.append({"id": rid, "status": m.get("status"), "target": m.get("target"),
                        "run_s": m.get("run_s"), "exit_code": m.get("exit_code")})
    return out


def device_status():
    if time.time() - STATE["device_t"] > 20:
        try:
            cli, host = connect()
            _, out, _ = sh(cli, "hostname; nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null "
                                "|| echo Orin; uptime -p")
            cli.close()
            STATE["device"] = {"ok": True, "host": host, "info": " · ".join(out.split("\n")).strip(" ·")}
        except Exception as e:                       # noqa: BLE001
            STATE["device"] = {"ok": False, "error": str(e)}
        STATE["device_t"] = time.time()
    return STATE["device"]


def tree():
    out = []
    for root, dirs, files in os.walk(PROGRAMS):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        rel = os.path.relpath(root, PROGRAMS)
        if rel != ".":
            out.append({"path": rel, "dir": True})
        out += [{"path": os.path.normpath(os.path.join(rel, f)), "dir": False}
                for f in files if not f.startswith(".")]
    return sorted(out, key=lambda x: x["path"])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, obj, code=200, ctype="application/json"):
        body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self.reply(open(os.path.join(HERE, "ui.html"), "rb").read(), ctype="text/html; charset=utf-8")
            if u.path == "/api/tree":
                return self.reply(tree())
            if u.path == "/api/file":
                return self.reply({"path": q["path"], "content": open(safe_path(q["path"])).read()})
            if u.path == "/api/run":
                return self.reply(run_view(q["id"], int(q.get("since", 0))))
            if u.path == "/api/runs":
                return self.reply(past_runs())
            if u.path == "/api/device":
                return self.reply(device_status())
            self.reply({"error": "not found"}, 404)
        except Exception as e:                       # noqa: BLE001
            self.reply({"error": f"{type(e).__name__}: {e}"}, 400)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            path = urlparse(self.path).path
            if path == "/api/file":
                full = safe_path(body["path"])
                if not full.endswith(EDITABLE):
                    raise ValueError("use one of: " + " ".join(EDITABLE))
                os.makedirs(os.path.dirname(full), exist_ok=True)
                open(full, "w").write(body.get("content", ""))
                return self.reply({"ok": True})
            if path == "/api/run":
                return self.reply({"id": start_run(body).id})
            if path == "/api/stop":
                if STATE["current"]:
                    STATE["current"].stop()
                return self.reply({"ok": True})
            if path == "/api/open":
                d = os.path.join(RESULTS, os.path.basename(body["id"]))
                subprocess.Popen(["xdg-open", d], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return self.reply({"ok": True})
            self.reply({"error": "not found"}, 404)
        except Exception as e:                       # noqa: BLE001
            self.reply({"error": f"{type(e).__name__}: {e}"}, 400)


# ── CLI ──────────────────────────────────────────────────────────────────────
COLORS = {"sys": "\033[36m", "build": "\033[33m", "err": "\033[31m", "out": ""}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ui = sub.add_parser("ui", help="start the web page")
    ui.add_argument("--no-browser", action="store_true")
    r = sub.add_parser("run", help="build + run one program on the device")
    r.add_argument("path")
    r.add_argument("--nsys", action="store_true", help="profile with Nsight Systems (report pulled back)")
    r.add_argument("--no-tegrastats", action="store_true")
    r.add_argument("--timeout", type=int)
    r.epilog = "program arguments go after --, e.g.  run programs/03_matmul_tiled.cu --nsys -- 2048"
    argv, prog_args = sys.argv[1:], []
    if "--" in argv:                                 # everything after -- goes to the program
        argv, prog_args = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    a = ap.parse_args(argv)

    if a.cmd == "run":
        run = Run(a.path, " ".join(shlex.quote(x) for x in prog_args), a.nsys,
                  not a.no_tegrastats, a.timeout)
        tty = sys.stdout.isatty()
        run.listeners.append(lambda k, t: print((COLORS[k] + t + "\033[0m") if tty and COLORS[k] else t,
                                                flush=True))
        try:
            run.execute()
        except KeyboardInterrupt:
            run.stop()
        sys.exit(0 if run.status == "done" else 1)

    url = f"http://127.0.0.1:{CFG['port']}/"
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", CFG["port"]), Handler)
    except OSError:                                  # already running (e.g. launcher clicked twice)
        print(f"gpulab already running on {url}")
        if not a.no_browser:
            webbrowser.open(url)
        return
    print(f"gpulab on {url}  (Ctrl+C to quit)")
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
