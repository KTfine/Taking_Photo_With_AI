# 和 AI 一起拍照

一个人自拍时，可以请助手看着取景画面给建议，也可以邀请虚拟角色小白龙走进镜头。试着说“从我肩后探出头”，在预览里看她的站位，再说“现在拍一张”。指导模式保存相机原图，合照模式把角色和实景一起保存为 PNG。

[![拍照助手系统架构，展示视觉和语音输入、模型对话、角色状态与合照渲染之间的关系](assets/architecture.png)](assets/architecture.svg)

**拍照指导**支持键盘和语音。助手结合当前画面与用户的拍摄目标，给出构图、表情或姿势建议。**合照**支持移动、换表情、坐下、扶墙和探头。固定机位下，客户端先定位场景中的静物并生成遮罩，随后逐帧更新人物轮廓，按角色的落脚位置调整大小和前后遮挡。

![口令测试第 23 条的实际输出，角色在原位换成思考表情后与人物合照](assets/co-photo.png)

上图是用生成的自习室场景测试“保持原位，做出思考的表情，再给我们拍一张”时保存的照片。该次测试中，角色脚点位移为 0 像素，保存的照片与动作完成后的画面逐像素一致。

## 实验结果

| 测了什么 | 测试结果 |
| --- | --- |
| 固定机位遮挡性能 | 640 × 480 受控回放的合成预览为 **29.97 FPS**。1280 × 720 实机输入的人物遮挡分析为 **21.80 FPS**。 |
| 角色站在真人前后 | 同一组 24 张全身照中，两个落点都正确的照片，本地方法为 **21/24**，模型直接指定大小与图层为 **12/24**。 |
| 正面座位的落座准确率 | 24 张单人照片中，开启坐沿 LSD 坐准 **13/24**，关闭后坐准 **10/24**。多坐准的 3 张都是石台或台阶。[三级评分与逐图数据](evaluation/README.md#正面座位的落座准确率) |
| 同一合照口令的交互耗时 | 三个场景各测 12 对，共 72 次调用。从提交口令到预览开始移动，本地景深定大小的中位数为 **1.44 秒**，模型返回大小为 **1.96 秒**。到回复收完且角色站定，分别为 **2.10 秒**和 **2.60 秒**，逐对耗时差中位数为 **+0.37 秒**（模型减本地）。[完整计时表](evaluation/README.md#同一合照口令的交互耗时) |
| 合照口令 | **30/32** 条达到登记的完成条件。5 条要求拍照的口令各保存一张，其余 27 条均保持预览。 |
| 用户体验 | 8 位参与者对四项体验的平均评分为 **3.78/5**。构图指导得分最高（4.25），最终合照得分最低（3.38）。 |

写报告时可查阅[实验方法与数据索引](evaluation/README.md)。其中包含逐次测试、匿名评分、人物理解和流式指令评估的 PPT 原图，以及可下载的 [Excel 汇总](evaluation/results.xlsx)。

## 在 Windows 上运行

准备 Python 3.12、摄像头和 DeepSeek API 密钥。在仓库根目录用 PowerShell 创建环境、安装依赖，并下载经过大小与 SHA-256 校验的视觉模型。

```powershell
py -3.12 -m venv .venv-client
.\.venv-client\Scripts\python.exe -m pip install -r requirements-client.txt -r requirements-voice.txt
.\.venv-client\Scripts\python.exe -m photo_assistant.vision.segmentation
.\.venv-client\Scripts\python.exe -m photo_assistant.vision.scene_objects
Copy-Item settings.example.json settings.json
```

在本机的 `settings.json` 中填入 `api_key`。首次体验可使用键盘输入并关闭语音，然后在终端输入拍摄目标。按预览窗口中的 **Q** 退出。拍下的照片保存在 `photos/`。

```powershell
.\.venv-client\Scripts\python.exe realtime_av_test.py --no-microphone --no-tts
```

启用语音时，填写 AssemblyAI 的 `assemblyai_api_key` 和火山引擎的 `volcengine_tts_api_key`，再运行 `.\scripts\start_client.ps1`。摄像头画面会随对话发送给 DeepSeek，启用听写后麦克风音频会发送给 AssemblyAI。可在[提示词配置](prompt_settings.json)中更改角色和回复语言。当前默认用英语回复。

## 实现与来源

视觉模块使用 PP-HumanSeg 更新真人轮廓，使用 SAM 2.1 Tiny 分割固定场景中的物体，并用 MiDaS 估计相对深度。[视觉模块](photo_assistant/vision/) · [PP-HumanSeg](https://github.com/opencv/opencv_zoo/tree/4.10.0/models/human_segmentation_pphumanseg) · [SAM 2.1 Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny) · [ONNX 转换](https://huggingface.co/cstr/sam2.1-hiera-tiny-ONNX) · [MiDaS v2.1](https://github.com/isl-org/MiDaS/releases/tag/v2_1)

客户端解析流式动作标签，并将动作交给本地合照模块。角色图库包含 22 张姿势立绘和两张移动过渡立绘。[实时客户端](photo_assistant/client.py) · [立绘与标签](models/avatars/white_dragon/catalog.json) · [初始客户端与协议来源](https://github.com/DDRP674/AIAA3800/tree/177d70afd6d8e6d95d619621c61117cef8cd59cd)

运行 `.\.venv-client\Scripts\python.exe -m unittest discover -s tests` 可离线检查随库的相机选择、动作解析、姿势、遮挡图层和快门行为。
