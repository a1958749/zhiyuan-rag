# 演示视频是怎么做出来的

`docs/video/agent-harness-demo.mp4` 全部由脚本生成，没有手工剪辑。网页部分是真实操作、真实模型调用；终端部分用真实命令的输出按时间重放；配音是 Windows 自带的语音合成。

| 步骤 | 命令 | 产物 |
|---|---|---|
| 1. 录真实命令的输出 | `python capture_cmd.py --out out/term/<名字>.json --display "<显示的命令>" -- <可执行文件绝对路径> <参数...>` | 每行输出和它出现的时间；`sk-` 开头的 key 会被打码 |
| 2. 生成配音 | `node -e "import('./storyboard.mjs').then(m=>console.log(JSON.stringify(m.lines())))" > out/lines.json`，再运行 `powershell -ExecutionPolicy Bypass -File tts.ps1 -In out/lines.json -OutDir out/audio > out/audio_durations.tsv` | 每句一个 WAV 和它的时长 |
| 3. 录画面 | 文档场景先用 pandoc 把 `README.md`、`docs/RESULTS_TEST150.md` 转成 `out/readme.html`、`out/results.html`（套 `doc.css`）；然后 `node record.mjs [cards\|docs\|term\|web\|s07_eval ...]`（网页部分要先 `harness serve`，端口 8765） | `out/frames/<场景>/`：无头 Edge 的屏幕帧和提示点时间 |
| 4. 剪辑 | `node edit.mjs` | `out/edl.json`：画面、配音、字幕、加速标记在成片里的时间 |
| 5. 合成 | `node compose.mjs edl.json agent-harness-demo.mp4` | 浏览器里用 canvas + MediaRecorder 实时编码，H.264 + AAC |
| 6. 检查 | `node verify.mjs agent-harness-demo.mp4 10 60 120` | 时长、能否拖动、有无音轨，并抽帧到 `out/check/` |

说明：

- 台词和字幕在 `storyboard.mjs` 里，一句话对应一个配音片段和一条字幕。录制脚本按配音长度控制操作节奏，保证说完一句才做下一步。
- 等模型回答的那段会被加速，并在右上角标出倍速和实际用时；终端输出太长时同样加速，标出实际用时。
- MediaRecorder 生成的是分片 MP4，头部时长为 0。如果本机有 ffmpeg，可以用 `ffmpeg -i in.mp4 -c copy -movflags +faststart out.mp4` 转成普通 MP4，不重新编码。
- `out/` 是工作目录（帧、音频、中间文件），不进 git。
- API key 只通过环境变量传给 `harness serve`，录制和合成脚本都不接触它。
