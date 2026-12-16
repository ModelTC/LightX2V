#!/usr/bin/env python3
"""通过 Start 启动 B 站直播；RefA2V/RefA2AV 模式由服务端 --task 决定。"""

import argparse
import json
from pathlib import Path

from websockets.sync.client import connect

from lightx2v.server.ws.protocol import ClientMessage, ServerMessage, Start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8765/v1/live")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output_url", required=True, help="RTMP 推流地址或 HTTP(S) WHIP 推流地址")
    parser.add_argument("--resolution", default="720p")
    parser.add_argument("--aspect_ratio", help="默认 720p 使用 9:19，其他分辨率使用 9:16")
    parser.add_argument(
        "--prompt",
        default=(
            "[Shot 1] A fixed camera frames <Subject 1> as in the reference image. She faces the camera with a relaxed posture "
            "and an attentive gaze. Her appearance, the background, and the lighting stay consistent throughout the shot."
        ),
    )
    parser.add_argument("--prompt_file", help="UTF-8 file containing the H3 visual prompt")
    parser.add_argument("--reference_audio", help="RefA2AV 的客户端本地 PCM WAV 声音参考，通过 Start.audio_data 上传一次；RefA2V 不传此项")
    parser.add_argument("--config_json", help="Optional JSON file with additional Start.config_json settings")
    args = parser.parse_args()
    if not args.output_url.startswith(("rtmp://", "http://", "https://")):
        parser.error("--output_url 必须是 rtmp://、http:// 或 https:// 推流地址")
    # 此 config 通过 Start.config_json 下发，服务端将其作为 stream_config 使用。
    # 本客户端不选择模型 task；连接前请用服务端启动参数选择 RefA2V 或 RefA2AV。
    # LLM/TTS 的 API Key 在服务端配置，不通过客户端传递。
    # 服务端 task=refa2av 时，模型根据 motion prompt 中的动作和台词生成音视频，
    # 不需要 TTS。声音参考通过 Start.audio_data 上传，仅用于初始化声音条件。
    # task=refa2v 时仍使用流式 TTS 作为驱动音频。
    # 竖屏避开顶部主播信息和左下角弹幕，其他画幅沿用左上角定位。
    aspect_ratio = args.aspect_ratio or ("9:19" if args.resolution == "720p" else "9:16")
    panel_x, panel_y = {("720p", "9:19"): (36, 100), ("720p", "9:16"): (24, 100)}.get((args.resolution, aspect_ratio), (0, 0))
    config = {
        "silence_duration": 30,
        "chat_history_max_length": 256,
        "event_batch_seconds": 0,
        "max_dm": 100,
        "tts_voice": "zh_female_linjianvhai_uranus_bigtts",
        # RefA2AV 使用 --reference_audio /path/on/client/voice_reference.wav 上传声音参考。
        # RefA2V 在音频接收结束且被 Reader 取完后、RefA2AV 在台词结束后恢复此 motion。
        # RefA2V 可通过 speaking_prompt 自定义说话动作，不需要台词或 <Audio 1>。
        "idle_prompt": (
            "[Shot 1] <Subject 1> looks quietly toward the camera. Her lips rest lightly together at their natural width, "
            "with the corners relaxed. Her jaw stays still and this resting mouth shape holds throughout the shot. She blinks occasionally."
        ),
        # overlay 模式将文字直接叠加在推流画面上。
        "padding_config": {
            "mode": "overlay",
            "x": panel_x,
            "y": panel_y,
            "width": 336,
            "max_lines": 10,  # 常驻提示和互动记录共用行数，高度随内容变化。
            "max_height": 300,
            "bg_opacity": 0.45,
            "bg_color": [255, 255, 255],
            "text_color": [0, 0, 0],
            # "stroke_color": [255, 255, 255],
            "start_texts": [
                "发弹幕参与互动，例如：",
                "  比个爱心",
                "  换一件绿色的毛衣",
                "  唱一首王菲的红豆",
            ],
            "font_size": 22,
            "spacing_line": 4,
            "start_x": 10,
            "start_y": 8,
            # 使用容器内的中文字体；Dockerfile_ws_deploy 已包含该字体的安装配置。
            # "font_path": "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        },
    }
    if args.config_json:
        overrides = json.loads(Path(args.config_json).read_text(encoding="utf-8"))
        if not isinstance(overrides, dict):
            parser.error("--config_json must contain a JSON object")
        panel = overrides.get("padding_config")
        if isinstance(panel, dict) and panel.get("mode", "overlay") == "overlay":
            overrides["padding_config"] = {**config["padding_config"], **panel}
        config.update(overrides)
    config.update({"input_url": "https://bilibili", "output_url": args.output_url, "resolution": args.resolution})
    # 协议字段是 map<string, string>；数值和嵌套对象统一编码成字符串。
    config = {key: value if isinstance(value, str) else json.dumps(value, ensure_ascii=False) for key, value in config.items()}
    image = Path(args.image)
    start = Start(
        request_id="bilibili-live",
        audio_format="pcm_s16le/16000/1",
        image_fromat=image.suffix.lstrip("."),
        image_data=[image.read_bytes()],
        audio_data=[Path(args.reference_audio).read_bytes()] if args.reference_audio else [],
        prompt=Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else args.prompt,
        aspect_ratio=aspect_ratio,
        config_json=config,
    )
    try:
        with connect(args.url, max_size=None) as websocket:
            websocket.send(ClientMessage(start=start).serialize())
            print("已发送 Start，请保持连接。模式由服务端决定：RefA2V 使用流式 TTS 驱动，RefA2AV 由模型生成音视频；Ctrl-C 停止。")
            for raw in websocket:
                if not isinstance(raw, bytes):
                    continue
                message = ServerMessage.parse(raw)
                if message.which() == "error":
                    raise SystemExit("%s: %s" % (message.error.code, message.error.message))
    except KeyboardInterrupt:
        print("直播会话已停止。")


if __name__ == "__main__":
    main()
