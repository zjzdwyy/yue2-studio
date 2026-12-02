#!/usr/bin/env python3
"""YuE2 Studio for ModelScope 创空间.

Cover/Create song generation UI. On a GPU (xGPU) space it calls the
yue2 CLI; on a CPU space it shows the UI and reports that GPU is
still being allocated.
"""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import gradio as gr

RUNS = Path(os.environ.get("YUE2_RUNS", "/tmp/yue2-runs"))


def gpu_status():
    try:
        import torch

        if torch.cuda.is_available():
            names = [
                torch.cuda.get_device_name(i)
                for i in range(torch.cuda.device_count())
            ]
            return "GPU 就绪：" + ", ".join(names)
    except Exception:
        pass
    return "当前是 CPU 实例，等待 xGPU 分配后即可生成。"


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

    yue2 = shutil.which("yue2")
    if not yue2:
        return None, (
            "生成后端尚未就绪：当前实例没有 GPU / YuE2 环境，"
            "等待 xGPU 分配后即可生成。\n" + gpu_status()
        )

    run_id = time.strftime("%Y%m%d-%H%M%S")
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    request = {
        "id": run_id,
        "style": style,
        "lyrics": lyrics,
        "cot": cot,
        "seed": int(seed),
    }
    if abc:
        (run_dir / "score.abc").write_text(abc, encoding="utf-8")
        request["abc_path"] = "score.abc"
    request_file = run_dir / "request.json"
    request_file.write_text(
        json.dumps(request, ensure_ascii=False), encoding="utf-8"
    )
    cmd = [
        yue2, "generate",
        "--request", str(request_file),
        "--cot", cot,
        "--device", "cuda",
        "--seed", str(int(seed)),
        "--cfg-scale", str(float(cfg)),
    ]
    started = time.time()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=3600,
            cwd=str(run_dir),
        )
    except subprocess.TimeoutExpired:
        return None, "生成超时（60 分钟），已停止。"
    elapsed = time.time() - started
    log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    audio = None
    for pattern in ("*.flac", "*.wav", "*.mp3"):
        found = sorted(
            run_dir.rglob(pattern),
            key=lambda p: p.stat().st_mtime, reverse=True,
        )
        if found:
            audio = found[0]
            break
    if audio:
        return str(audio), f"完成，用时 {elapsed / 60:.1f} 分钟。\n" + log[-2000:]
    return None, f"生成失败，退出码 {proc.returncode}。\n" + log[-4000:]


with gr.Blocks(title="YuE2 Studio") as demo:
    gr.Markdown("# YuE2 Studio — 乐爷AI音乐")
    gr.Markdown(
        "Cover 模式：Planning 选 melody 并填 ABC 谱；"
        "Create 模式：选 full，不填 ABC。"
    )
    gr.Markdown(gpu_status())
    style = gr.Textbox(label="Style", lines=3)
    lyrics = gr.Textbox(label="Lyrics 歌词", lines=12)
    abc = gr.Textbox(label="ABC 谱（Cover 用）", lines=10)
    with gr.Row():
        cot = gr.Radio(
            ["melody", "full", "off"], value="melody",
            label="Planning (cot)",
        )
        seed = gr.Number(value=20261251, precision=0, label="Seed")
        cfg = gr.Slider(0, 3, value=2.0, step=0.1, label="CFG scale")
    btn = gr.Button("Generate song", variant="primary")
    audio = gr.Audio(label="Your song", type="filepath")
    status = gr.Textbox(label="状态 / 日志", lines=10)
    btn.click(
        generate,
        inputs=[style, lyrics, abc, cot, seed, cfg],
        outputs=[audio, status],
    )

demo.queue(default_concurrency_limit=1)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
