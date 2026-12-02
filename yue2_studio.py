#!/usr/bin/env python3
"""YuE2 Studio web UI for Kaggle T4 x2.

Run inside the Kaggle notebook after the YuE2 install cell:
    !YUE2_STUDIO_PASSWORD=<your-password> python /kaggle/working/yue2_studio.py
Prints a Cloudflare quick-tunnel URL. Login: leye / $YUE2_STUDIO_PASSWORD
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

WORK = Path("/kaggle/working")
YUE2 = WORK / "YuE" / ".venv" / "bin" / "yue2"
RUNS = WORK / "yue2-studio-runs"
PORT = 7860


def ensure_gradio():
    try:
        import gradio  # noqa: F401
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "gradio"]
        )


def start_tunnel():
    exe = WORK / "cloudflared"
    if not exe.exists():
        url = (
            "https://github.com/cloudflare/cloudflared/releases/latest/"
            "download/cloudflared-linux-amd64"
        )
        print("Downloading cloudflared...", flush=True)
        urllib.request.urlretrieve(url, exe)
        exe.chmod(0o755)
    token = os.environ.get("YUE2_TUNNEL_TOKEN", "").strip()
    if token:
        cmd = [str(exe), "tunnel", "run", "--token", token]
        print("\n" + "=" * 60, flush=True)
        print("YUE2 STUDIO URL: https://yue2.zjzdwyy.de5.net", flush=True)
        print("Login user: leye", flush=True)
        print("=" * 60 + "\n", flush=True)
    else:
        cmd = [str(exe), "tunnel", "--url", f"http://127.0.0.1:{PORT}"]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    def watch():
        for line in proc.stdout:
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if m:
                print("\n" + "=" * 60, flush=True)
                print("YUE2 STUDIO URL:", m.group(0), flush=True)
                print("Login user: leye", flush=True)
                print("=" * 60 + "\n", flush=True)

    threading.Thread(target=watch, daemon=True).start()
    return proc


def generate(style, lyrics, abc, cot, seed, cfg):
    style = (style or "").strip()
    lyrics = (lyrics or "").strip()
    abc = (abc or "").strip()
    if not style:
        return None, "请先填 Style。"
    if not lyrics:
        return None, "请先填歌词。"
    if cot == "melody" and not abc:
        return None, "Cover/melody 模式需要填 ABC 谱。"
    if not YUE2.exists():
        return None, f"找不到 YuE2 CLI: {YUE2}，请先运行 Notebook 的安装 Cell。"

    run_id = time.strftime("%Y%m%d-%H%M%S")
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    lyrics_file = run_dir / "lyrics.txt"
    lyrics_file.write_text(lyrics, encoding="utf-8")

    request = {
        "id": run_id,
        "style": style,
        "lyrics": lyrics,
        "cot": cot,
        "seed": int(seed),
    }
    if abc:
        abc_file = run_dir / "score.abc"
        abc_file.write_text(abc, encoding="utf-8")
        request["abc_path"] = "score.abc"
    request_file = run_dir / "request.json"
    request_file.write_text(
        json.dumps(request, ensure_ascii=False), encoding="utf-8"
    )
    cmd = [
        str(YUE2), "generate",
        "--request", str(request_file),
        "--cot", cot,
        "--device", "cuda",
        "--low-vram",
        "--seed", str(int(seed)),
        "--cfg-scale", str(float(cfg)),
    ]

    started = time.time()
    try:
        env = dict(os.environ)
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=3600,
            cwd=str(run_dir), env=env,
        )
    except subprocess.TimeoutExpired:
        return None, "生成超时（60 分钟），已停止。"
    elapsed = time.time() - started
    log = (proc.stdout or "") + "\n" + (proc.stderr or "")

    audio = None
    for pattern in ("*.flac", "*.wav", "*.mp3"):
        found = sorted(
            run_dir.rglob(pattern),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if found:
            audio = found[0]
            break

    result = ""
    result_file = run_dir / "result.json"
    if result_file.exists():
        try:
            result = json.dumps(
                json.loads(result_file.read_text(encoding="utf-8")),
                ensure_ascii=False, indent=2,
            )
        except Exception:
            result = result_file.read_text(
                encoding="utf-8", errors="replace"
            )

    status = (
        f"完成，用时 {elapsed / 60:.1f} 分钟。文件: {audio}\n{result}"
        if audio
        else f"生成失败，退出码 {proc.returncode}。\n{result}"
    )
    return (str(audio) if audio else None), status + "\n\n" + log[-4000:]


def main():
    ensure_gradio()
    import gradio as gr

    RUNS.mkdir(parents=True, exist_ok=True)
    password = os.environ.get("YUE2_STUDIO_PASSWORD", "yue2-t4")

    with gr.Blocks(title="YuE2 Studio (Kaggle T4)") as demo:
        gr.Markdown("# YuE2 Studio — Kaggle T4 x2")
        gr.Markdown(
            "Cover 模式：cot 选 melody 并填 ABC 谱；"
            "Create 模式：cot 选 full，不填 ABC。"
        )
        style = gr.Textbox(label="Style", lines=3)
        lyrics = gr.Textbox(label="Lyrics 歌词", lines=12)
        abc = gr.Textbox(label="ABC 谱（Cover 用）", lines=10)
        with gr.Row():
            cot = gr.Radio(
                ["melody", "full", "off"], value="melody", label="Planning (cot)"
            )
            seed = gr.Number(value=20261251, precision=0, label="Seed")
            cfg = gr.Slider(0, 3, value=2.0, step=0.1, label="CFG scale")
        btn = gr.Button("Generate song", variant="primary")
        audio = gr.Audio(label="Your song", type="filepath")
        status = gr.Textbox(label="状态 / 日志", lines=12)
        btn.click(
            generate,
            inputs=[style, lyrics, abc, cot, seed, cfg],
            outputs=[audio, status],
        )

    demo.queue(default_concurrency_limit=1)
    start_tunnel()
    demo.launch(
        server_name="0.0.0.0",
        server_port=PORT,
        auth=("leye", password),
        share=False,
    )


if __name__ == "__main__":
    main()
