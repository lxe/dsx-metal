#!/usr/bin/env python3
"""Run and record the 90x23 midnight-themed live Pi + dsx-metal (Apple M5 Ultra)
DeepSeek-V4.1-Flash-1214 2-turn 3D Braille C60 Buckyball benchmark @ 60fps Wayland capture.
"""

import json
import os
import signal
import statistics
import subprocess
import threading
import time
import urllib.request

WORKDIR = "/home/lxe/dsx-m5-bucky-demo"
SOCK = "dsx-m5-bucky-60fps"
SESS = "demo"
KITTY_CLASS = "dsx-m5-bucky-60fps"
SLOTS_URL = "http://192.168.0.53:8080/slots"
CHAT_URL = "http://192.168.0.53:8080/v1/chat/completions"
ARTIFACT_DIR = "/home/lxe/.gemini/antigravity/brain/3a5d9b4d-3485-4984-aca7-8e54cc7f92cd"


def sh(cmd, check=True):
    return subprocess.run(cmd, check=check, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def tmux(*args, check=True):
    return sh(["tmux", "-L", SOCK, *args], check=check)


def get_slot():
    try:
        with urllib.request.urlopen(SLOTS_URL, timeout=1.0) as r:
            d = json.loads(r.read().decode())
            return d[0] if d else {}
    except Exception:
        return {}


def pane_text(target):
    r = tmux("capture-pane", "-t", target, "-p", check=False)
    return r.stdout


def wait_for_turn_done(min_wait=4.0, timeout=240.0):
    t0 = time.time()
    saw_busy = False
    idle_since = None
    while time.time() - t0 < timeout:
        slot = get_slot()
        state = slot.get("live", {}).get("state", "idle")
        txt = pane_text(f"{SESS}:0.0")
        tail = "\n".join(txt.splitlines()[-4:])
        working = ("Working" in txt) or ("Thinking" in txt and "❯" not in tail) or (state != "idle")
        if working:
            saw_busy = True
            idle_since = None
        else:
            if saw_busy and (time.time() - t0) >= min_wait:
                if idle_since is None:
                    idle_since = time.time()
                elif time.time() - idle_since >= 2.2:
                    return True
        time.sleep(0.15)
    return False


def find_kitty_geometry(timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = sh(["hyprctl", "clients", "-j"], check=False)
        if r.returncode == 0 and r.stdout.strip():
            try:
                clients = json.loads(r.stdout)
                for c in clients:
                    if c.get("class") == KITTY_CLASS and c.get("mapped", True):
                        x, y = c["at"]
                        w, h = c["size"]
                        if w > 100 and h > 100:
                            return x, y, w, h, c.get("workspace", {}).get("id")
            except Exception:
                pass
        time.sleep(0.2)
    raise RuntimeError(f"Could not find mapped Hyprland window with class={KITTY_CLASS}")


def launch_kitty_viewer():
    sh(["pkill", "-f", f"kitty --class {KITTY_CLASS}"], check=False)
    time.sleep(0.25)
    cmd = [
        "kitty",
        "--class", KITTY_CLASS,
        "--title", "dsx-metal · DeepSeek-V4.1-Flash-1214 (M5 Ultra) C60 Buckyball Bench",
        "-o", "font_size=18",
        "-o", "initial_window_width=90c",
        "-o", "initial_window_height=23c",
        "-o", "remember_window_size=no",
        "-o", "window_padding_width=10",
        "-o", "confirm_os_window_close=0",
        "-o", "background_opacity=1.0",
        "-o", "background_blur=0",
        "-o", "background=#0d1117",
        "-o", "foreground=#eef2ff",
        "-o", "color0=#1b2538",
        "-o", "color1=#f87171",
        "-o", "color2=#38e8b0",
        "-o", "color3=#fbbf24",
        "-o", "color4=#56d4f5",
        "-o", "color5=#c084fc",
        "-o", "color6=#22d3ee",
        "-o", "color7=#cbd5e1",
        "tmux", "-L", SOCK, "attach-session", "-t", SESS,
    ]
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    x, y, w, h, ws = find_kitty_geometry(timeout=10.0)
    sh(["hyprctl", "dispatch", "focuswindow", f"class:^{KITTY_CLASS}$"], check=False)
    time.sleep(0.35)
    x, y, w, h, ws = find_kitty_geometry(timeout=5.0)
    print(f"[record] Hyprland Kitty viewer ready: {x},{y} {w}x{h} (ws={ws})", flush=True)
    return x, y, w, h


class TelemetrySampler:
    def __init__(self):
        self.stop_ev = threading.Event()
        self.decode_samples = []
        self.prefill_samples = []
        self.peak_decode = 0.0
        self.peak_prefill = 0.0
        self.last_slot = {}
        self.base_tot = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        s = get_slot()
        if s:
            self.base_tot = int(s.get("live", {}).get("total_tokens_served", 0) or 0)
        self.thread.start()

    def stop(self):
        self.stop_ev.set()
        self.thread.join(timeout=2.0)

    def _run(self):
        while not self.stop_ev.is_set():
            s = get_slot()
            if s:
                self.last_slot = s
                live = s.get("live", {})
                st = live.get("state", "idle")
                inst = float(live.get("instant_tok_per_sec", 0.0) or 0.0)
                dec = float(live.get("decode_tok_per_sec", 0.0) or 0.0)
                pf = float(live.get("prefill_tok_per_sec", 0.0) or 0.0)
                last_pf = float(live.get("last_prefill_tok_per_sec", 0.0) or 0.0)
                if st == "decode":
                    v = inst if inst > 0 else dec
                    if v > 0:
                        self.decode_samples.append(v)
                        if v > self.peak_decode:
                            self.peak_decode = v
                if st == "prefill" and pf > 0:
                    self.prefill_samples.append(pf)
                    if pf > self.peak_prefill:
                        self.peak_prefill = pf
                elif last_pf > self.peak_prefill:
                    self.peak_prefill = last_pf
            time.sleep(0.12)


def main():
    os.makedirs(WORKDIR, exist_ok=True)
    bucky_py = os.path.join(WORKDIR, "bucky.py")
    if os.path.exists(bucky_py):
        os.remove(bucky_py)

    raw_mp4 = os.path.join(WORKDIR, "dsx_m5_bucky_raw60.mp4")
    mp4_1x = os.path.join(ARTIFACT_DIR, "dsx-m5-bucky-low-60fps-1x.mp4")
    mp4_3x = os.path.join(ARTIFACT_DIR, "dsx-m5-bucky-low-60fps-3x.mp4")
    if os.path.exists(raw_mp4):
        os.remove(raw_mp4)

    tmux("kill-server", check=False)
    time.sleep(0.3)

    # Pre-warm dsx-metal server
    try:
        warm_body = json.dumps({
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": [{"role": "user", "content": "Say hi in 4 words."}],
            "max_tokens": 24,
            "reasoning_effort": "low",
        }).encode()
        req = urllib.request.Request(CHAT_URL, data=warm_body, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=60).read()
    except Exception as e:
        print(f"[record] Warmup warning: {e}", flush=True)

    # Locked 90x23 tmux layout: top-left Pi (45x20), top-right Buckyball (44x20), bottom HUD (90x2)
    tmux("new-session", "-d", "-s", SESS, "-x", "90", "-y", "23", "-c", WORKDIR)
    tmux("set-option", "-g", "status", "off")
    tmux("set-option", "-g", "window-size", "manual")
    tmux("set-option", "-g", "default-terminal", "tmux-256color")
    tmux("set-option", "-ga", "terminal-overrides", ",*:Tc")
    tmux("set-option", "-g", "pane-border-style", "fg=#2a3a5e,bg=#0d1117")
    tmux("set-option", "-g", "pane-active-border-style", "fg=#56d4f5,bg=#0d1117")
    tmux("set-option", "-g", "window-style", "bg=#0d1117,fg=#eef2ff")
    tmux("set-option", "-g", "window-active-style", "bg=#0d1117,fg=#eef2ff")
    tmux("resize-window", "-t", f"{SESS}:0", "-x", "90", "-y", "23")

    tmux("split-window", "-v", "-l", "2", "-t", f"{SESS}:0.0", "-c", WORKDIR, f"python3 {WORKDIR}/dsx_m5_hud.py")
    tmux("split-window", "-h", "-l", "44", "-t", f"{SESS}:0.0", "-c", WORKDIR)

    wait_cmd = (
        "clear && printf '\\033[?25l\\n\\n\\n\\n\\n\\n\\n\\n"
        "     \\033[1;38;2;86;212;245mdsx-metal NAX\\033[0m \\033[38;2;192;132;252m·\\033[0m "
        "\\033[1;38;2;238;242;255mM5 Ultra\\033[0m\\n"
        "      \\033[38;2;126;144;184mWaiting for bucky.py...\\033[0m' && sleep 300"
    )
    tmux("send-keys", "-t", f"{SESS}:0.1", wait_cmd, "Enter")

    pi_cmd = (
        f"cd {WORKDIR} && /home/lxe/.local/share/pnpm/bin/pi --no-skills --no-mcp --no-session --no-extensions "
        f"-e {WORKDIR}/live_edit_renderer.ts "
        f"--theme {WORKDIR}/midnight.json --use-theme midnight "
        f"--provider dsx-m5 --model DeepSeek-V4.1-Flash-1214:low"
    )
    tmux("send-keys", "-t", f"{SESS}:0.0", pi_cmd, "Enter")

    t0 = time.time()
    while time.time() - t0 < 25.0:
        txt = pane_text(f"{SESS}:0.0")
        if "Select authentication method" in txt or "Sign in with" in txt:
            tmux("send-keys", "-t", f"{SESS}:0.0", "Escape")
            time.sleep(0.5)
            continue
        if "DeepSeek-V4.1" in txt or "0.0%/64k" in txt or "dsx-m5-bucky-demo" in txt:
            time.sleep(0.8)
            txt2 = pane_text(f"{SESS}:0.0")
            if "Select authentication method" in txt2 or "Sign in with" in txt2:
                tmux("send-keys", "-t", f"{SESS}:0.0", "Escape")
                time.sleep(0.5)
                continue
            break
        time.sleep(0.3)
    time.sleep(1.0)

    tmux("select-pane", "-t", f"{SESS}:0.0")
    tmux("send-keys", "-t", f"{SESS}:0.0", "C-o")
    time.sleep(0.8)

    x, y, w, h = launch_kitty_viewer()
    tmux("resize-window", "-t", f"{SESS}:0", "-x", "90", "-y", "23", check=False)
    time.sleep(0.5)

    wf_cmd = [
        "wf-recorder",
        "-g", f"{x},{y} {w}x{h}",
        "-r", "60",
        "-c", "libx264",
        "-p", "crf=15",
        "-p", "preset=fast",
        "-p", "pix_fmt=yuv420p",
        "-f", raw_mp4,
    ]
    wf_proc = subprocess.Popen(wf_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    time.sleep(0.6)
    assert wf_proc.poll() is None, f"wf-recorder failed: {wf_proc.stderr.read().decode()}"
    print(f"[record] wf-recorder started @ 60fps on {x},{y} {w}x{h} -> {raw_mp4}", flush=True)

    sampler = TelemetrySampler()
    sampler.start()
    t_rec_start = time.time()
    marks = {}

    # Turn 1: Exact un-steered C60 buckyball prompt
    prompt1 = (
        "Create bucky.py: a smooth 30fps spinning 3D wireframe C60 buckyball "
        "(truncated icosahedron, 60 vertices and 90 edges) rendered in the terminal using "
        "Unicode Braille characters with depth-shaded electric cyan-to-violet 24-bit ANSI "
        "truecolor and bright white vertex dots. Fit cleanly inside the current terminal size "
        "without clipping, flush each frame cleanly, run `timeout 0.4 python3 bucky.py >/dev/null; echo exit=$?` "
        "once to verify zero errors, and reply in one short sentence."
    )
    t1_start = time.time()
    tmux("send-keys", "-t", f"{SESS}:0.0", "-l", prompt1)
    time.sleep(0.3)
    tmux("send-keys", "-t", f"{SESS}:0.0", "Enter")

    print("[record] Waiting for Turn 1...", flush=True)
    ok1 = wait_for_turn_done(min_wait=4.0, timeout=240.0)
    t1_elapsed = time.time() - t1_start
    marks["write"] = (t1_start - t_rec_start) + t1_elapsed * 0.55
    slot_t1 = get_slot().get("live", {})
    print(
        f"[record] Turn 1 done={ok1} in {t1_elapsed:.1f}s | bucky.py={os.path.exists(bucky_py)} | "
        f"last_pp={slot_t1.get('last_prefill_tok_per_sec', 0):.1f} t/s | last_dec={slot_t1.get('last_decode_tok_per_sec', 0):.1f} t/s | "
        f"acc={slot_t1.get('last_avg_tok_per_step', 0):.2f}x",
        flush=True,
    )
    assert os.path.exists(bucky_py), "bucky.py was not created!"

    tmux("send-keys", "-t", f"{SESS}:0.1", "C-c")
    time.sleep(0.2)
    tmux("send-keys", "-t", f"{SESS}:0.1", f"clear && python3 -u {bucky_py}", "Enter")
    time.sleep(2.5)
    marks["bucky1"] = time.time() - t_rec_start
    time.sleep(3.0)

    # Turn 2: Exact un-steered upgrade prompt
    t2_start = time.time()
    prompt2 = (
        "In a single edit to bucky.py, make the buckyball bounce elastically inside the pane "
        "boundaries with a subtle spin kick on each wall hit (never clipping), add a counter-rotating "
        "golden-amber wireframe icosahedron core inside it, and draw a fading mint-emerald circular "
        "shockwave ring on each bounce. Run `timeout 0.4 python3 bucky.py >/dev/null; echo exit=$?` once "
        "to verify zero errors, then reply in one short sentence."
    )
    tmux("select-pane", "-t", f"{SESS}:0.0")
    tmux("send-keys", "-t", f"{SESS}:0.0", "-l", prompt2)
    time.sleep(0.3)
    tmux("send-keys", "-t", f"{SESS}:0.0", "Enter")

    print("[record] Waiting for Turn 2...", flush=True)
    ok2 = wait_for_turn_done(min_wait=4.0, timeout=240.0)
    t2_elapsed = time.time() - t2_start
    marks["edit"] = (t2_start - t_rec_start) + t2_elapsed * 0.50
    slot_t2 = get_slot().get("live", {})
    print(
        f"[record] Turn 2 done={ok2} in {t2_elapsed:.1f}s | "
        f"last_pp={slot_t2.get('last_prefill_tok_per_sec', 0):.1f} t/s | last_dec={slot_t2.get('last_decode_tok_per_sec', 0):.1f} t/s | "
        f"acc={slot_t2.get('last_avg_tok_per_step', 0):.2f}x",
        flush=True,
    )

    tmux("send-keys", "-t", f"{SESS}:0.1", "C-c")
    time.sleep(0.2)
    tmux("send-keys", "-t", f"{SESS}:0.1", f"clear && python3 -u {bucky_py}", "Enter")
    time.sleep(3.5)
    marks["bucky2"] = time.time() - t_rec_start
    time.sleep(4.5)

    total_elapsed = time.time() - t_rec_start
    hud_txt = pane_text(f"{SESS}:0.2")
    pi_txt = pane_text(f"{SESS}:0.0")
    sampler.stop()

    wf_proc.send_signal(signal.SIGINT)
    try:
        wf_proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        wf_proc.terminate()
        wf_proc.wait(timeout=5)
    print(f"[record] wf-recorder stopped cleanly ({os.path.getsize(raw_mp4)} bytes)", flush=True)

    # Encode rock-solid CFR 60fps 1x & 3x MP4s
    sh([
        "ffmpeg", "-y", "-i", raw_mp4,
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=60",
        "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        mp4_1x,
    ])
    sh([
        "ffmpeg", "-y", "-i", raw_mp4,
        "-vf", "setpts=PTS/3.0,scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=60",
        "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        mp4_3x,
    ])
    sh(["cp", mp4_1x, mp4_3x, WORKDIR + "/"])
    for name, ts in marks.items():
        out_png = os.path.join(ARTIFACT_DIR, f"frame-dsx-m5-bucky-low-{name}.png")
        sh(["ffmpeg", "-y", "-ss", f"{max(0.1, ts):.2f}", "-i", mp4_1x, "-vframes", "1", out_png])
        sh(["cp", out_png, WORKDIR + "/"])

    # Clean up viewer kitty window + tmux session
    sh(["pkill", "-f", f"kitty --class {KITTY_CLASS}"], check=False)
    tmux("kill-server", check=False)

    final_live = sampler.last_slot.get("live", {})
    tot_served = int(final_live.get("total_tokens_served", 0) or 0)
    session_toks = max(0, tot_served - (sampler.base_tot or 0))
    report = {
        "turn1_ok": ok1,
        "turn1_wall_s": round(t1_elapsed, 2),
        "turn1_last_prefill_tps": round(float(slot_t1.get("last_prefill_tok_per_sec", 0.0) or 0.0), 1),
        "turn1_last_decode_tps": round(float(slot_t1.get("last_decode_tok_per_sec", 0.0) or 0.0), 1),
        "turn1_acc_x": round(float(slot_t1.get("last_avg_tok_per_step", 0.0) or 0.0), 2),
        "turn2_ok": ok2,
        "turn2_wall_s": round(t2_elapsed, 2),
        "turn2_last_prefill_tps": round(float(slot_t2.get("last_prefill_tok_per_sec", 0.0) or 0.0), 1),
        "turn2_last_decode_tps": round(float(slot_t2.get("last_decode_tok_per_sec", 0.0) or 0.0), 1),
        "turn2_acc_x": round(float(slot_t2.get("last_avg_tok_per_step", 0.0) or 0.0), 2),
        "total_wall_s": round(total_elapsed, 2),
        "session_tokens": session_toks,
        "peak_decode_tps": round(sampler.peak_decode, 1),
        "median_decode_tps": round(statistics.median(sampler.decode_samples), 1) if sampler.decode_samples else 0.0,
        "peak_prefill_tps": round(sampler.peak_prefill, 1),
        "hud_final": hud_txt.strip(),
        "pi_tail": "\n".join(pi_txt.splitlines()[-10:]),
        "marks_s": {k: round(v, 2) for k, v in marks.items()},
        "mp4_1x": mp4_1x,
        "mp4_3x": mp4_3x,
    }
    with open(os.path.join(WORKDIR, "bucky_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("[record] SUMMARY:\n" + json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
