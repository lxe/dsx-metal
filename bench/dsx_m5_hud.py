#!/usr/bin/env python3
"""Compact 90-column 2x-font live telemetry HUD for dsx-metal on Apple M5 Ultra 512GB."""

import json
import os
import shutil
import sys
import time
import urllib.request

URL = os.environ.get("DSX_SLOTS_URL", "http://192.168.0.53:8080/slots")
SPARK = " ▁▂▃▄▅▆▇█"


def fetch_slots() -> dict:
    try:
        with urllib.request.urlopen(URL, timeout=0.5) as r:
            data = json.loads(r.read().decode())
            if isinstance(data, list) and data:
                return data[0]
    except Exception:
        pass
    return {}


def main() -> None:
    history = [0.0] * 18
    peak_tps = 0.0
    last_good_tps = 0.0
    peak_pf_tps = 0.0
    last_step_acc = 0.0
    base_tot = None
    base_reqs = None
    total_toks = 0

    sys.stdout.write("\x1b[?25l\x1b[2J")
    sys.stdout.flush()

    BG = "\x1b[48;2;15;21;36m"
    RST = "\x1b[0m"
    BOLD = "\x1b[1m"
    DIM = "\x1b[38;2;126;144;184m"
    WHITE = "\x1b[38;2;238;242;255m"
    CYAN = "\x1b[38;2;86;212;245m"
    GREEN = "\x1b[38;2;56;232;176m"
    AMBER = "\x1b[38;2;251;191;36m"
    PURPLE = "\x1b[38;2;192;132;252m"
    BRAND = "\x1b[1;38;2;13;17;23;48;2;86;212;245m"

    try:
        while True:
            _cols = shutil.get_terminal_size((90, 2)).columns
            slot = fetch_slots()
            live = slot.get("live", {}) if isinstance(slot, dict) else {}

            state = str(live.get("state", "idle"))
            inst_tps = float(live.get("instant_tok_per_sec", 0.0) or 0.0)
            avg_tps = float(live.get("decode_tok_per_sec", 0.0) or 0.0)
            last_tps = float(live.get("last_decode_tok_per_sec", 0.0) or 0.0)
            pf_tps = float(live.get("prefill_tok_per_sec", 0.0) or 0.0)
            last_pf_tps = float(live.get("last_prefill_tok_per_sec", 0.0) or 0.0)
            step_acc = float(live.get("last_avg_tok_per_step", 0.0) or 0.0)
            dec_n = int(live.get("decoded_tokens", 0) or 0)
            tot_n = int(live.get("total_tokens_served", 0) or 0)
            tot_reqs = int(live.get("total_requests", 0) or 0)
            n_ctx = int(slot.get("n_ctx", 65536) or 65536)

            if base_tot is None and slot:
                base_tot = tot_n
                base_reqs = tot_reqs

            session_active = (base_reqs is not None and tot_reqs > base_reqs) or (state != "idle")
            if session_active:
                cur_pf = pf_tps if pf_tps > 0.0 else last_pf_tps
                if cur_pf > peak_pf_tps:
                    peak_pf_tps = cur_pf
                if step_acc > 0.0:
                    last_step_acc = step_acc

            if state == "decode":
                cur_tps = inst_tps if inst_tps > 0.0 else avg_tps
                if cur_tps > 0.0:
                    last_good_tps = cur_tps
                    if cur_tps > peak_tps:
                        peak_tps = cur_tps
            elif last_tps > 0.0 and total_toks > 0:
                last_good_tps = last_tps
                if last_tps > peak_tps:
                    peak_tps = last_tps

            total_toks = max(0, (tot_n - (base_tot or 0)) + (dec_n if state != "idle" else 0))

            sample = inst_tps if state == "decode" else 0.0
            history.append(sample)
            if len(history) > 18:
                history.pop(0)

            if state == "decode":
                badge = f"{BG}{BOLD}{GREEN}● DEC{RST}{BG}"
                live_str = f"{BOLD}{GREEN}{inst_tps:5.1f} t/s{RST}{BG}"
            elif state == "prefill":
                badge = f"{BG}{BOLD}{AMBER}● PRE{RST}{BG}"
                live_str = f"{BOLD}{AMBER}{pf_tps:6.0f} t/s{RST}{BG}"
            else:
                badge = f"{BG}{DIM}○ IDL{RST}{BG}"
                live_str = f"{BOLD}{CYAN}{last_good_tps:5.1f} t/s{RST}{BG}"

            avg_disp = (avg_tps if avg_tps > 0.0 else last_tps) if total_toks > 0 else 0.0
            ctx_lbl = f"{n_ctx // 1024}K"

            row1 = (
                f"{BRAND} dsx-m5 {RST}{BG} "
                f"{BOLD}{WHITE}DS-V4.1-Flash{RST}{BG} "
                f"{DIM}NAX·{ctx_lbl}{RST}{BG} "
                f"{badge} {live_str} "
                f"{DIM}AVG{RST}{BG} {WHITE}{avg_disp:5.1f}{RST}{BG} "
                f"{DIM}PK{RST}{BG} {GREEN}{peak_tps:5.1f}{RST}{BG} "
                f"{DIM}TOK{RST}{BG} {WHITE}{total_toks:4d}{RST}{BG}"
            )

            scale_max = max(120.0, max(history) * 1.05)
            spark_chars = []
            for v in history:
                idx = int(round((v / scale_max) * (len(SPARK) - 1))) if v > 0 else 0
                idx = max(0, min(len(SPARK) - 1, idx))
                ch = SPARK[idx]
                if v >= 90.0:
                    spark_chars.append(f"{GREEN}{ch}")
                elif v > 0.0:
                    spark_chars.append(f"{CYAN}{ch}")
                else:
                    spark_chars.append(f"{DIM}▁")
            spark_str = "".join(spark_chars) + f"{RST}{BG}"

            pf_disp = f"{peak_pf_tps/1000.0:3.1f}K" if peak_pf_tps >= 1000.0 else f"{peak_pf_tps:4.0f}"
            acc_disp = f"{last_step_acc:3.1f}" if last_step_acc > 0.0 else " - "

            row2 = (
                f"{BG} {DIM}t/s{RST}{BG} [{spark_str}] "
                f"{CYAN}M5 Ultra{RST}{BG} {DIM}288G/512G{RST}{BG} "
                f"{DIM}PP{RST}{BG} {AMBER}{pf_disp}{RST}{BG} "
                f"{DIM}ACC{RST}{BG} {GREEN}{acc_disp}x{RST}{BG} "
                f"{PURPLE}DSPARK+NAX{RST}{BG}"
            )

            out = (
                f"\x1b[1;1H{BG}{row1}\x1b[K{RST}"
                f"\x1b[2;1H{BG}{row2}\x1b[K{RST}"
            )
            sys.stdout.write(out)
            sys.stdout.flush()
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[?25h\x1b[0m\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
