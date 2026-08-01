# 多模态智能客服系统 (Multimodal Customer Service System)

一个面向电商客服场景的多模态智能客服系统，集成了 **大语言模型（LLM）**、**语音识别（ASR）**、**语音合成（TTS）**、**视觉语言模型（VLM）**、**YOLO 目标检测** 和 **RAG 知识库检索**，支持文本、语音、图像多模态交互。

## 功能特性

- 🗨️ **智能对话**：基于 LLM 的多轮对话，接入硅基流动（SiliconFlow）大模型 API
- 🎤 **语音交互**：ASR 语音转文字 + TTS 文字转语音，实现完整语音闭环
- 📷 **服装缺陷检测**：基于 YOLO11 微调的服装缺陷检测，并支持 VLM 视觉语言模型识别图像问题
- 📚 **RAG 知识库**：基于 bge-small-zh Embedding + ChromaDB 的商品知识库检索，回答更准确
- 🌐 **多端前端**：Gradio 演示界面 + 原生 HTML 页面

## 系统架构

```
multimodel_cs/
├── app.py               # FastAPI 后端入口
├── gradio_app.py        # Gradio 前端演示
├── Chat.html            # HTML 前端页面
├── config.py            # 全局配置
├── requirements.txt     # 依赖清单
├── api/
│   └── routes.py        # API 路由
├── modules/
│   ├── llm.py           # 大语言模型对话
│   ├── asr.py           # 语音识别
│   ├── tts.py           # 语音合成
│   ├── detector.py      # YOLO 目标检测
│   ├── vlm.py           # 视觉语言模型
│   └── rag.py           # RAG 知识库检索
├── storage/
│   └── db.py            # 数据持久化
├── data/
│   └── knowledge_base.json  # 商品知识库
├── static/              # 静态资源（测试图片/音频）
└── chat.db              # 会话数据库
```

## 环境配置

1. 创建 Python 环境并安装依赖：
   ```bash
   conda create -n multimodel_cs_env python=3.10
   conda activate multimodel_cs_env
   pip install -r requirements.txt
   ```

2. 配置环境变量（`.env`）：
   ```
   SILICONFLOW_API_KEY=你的硅基流动API密钥
   ```

3. **语音功能**（TTS）需要安装 ffmpeg 并配置环境变量。

## 启动项目

```bash
# 1. 启动 FastAPI 后端
python app.py

# 2. 启动 Gradio 前端
python gradio_app.py

# 3. 启动 HTML 前端
python -m http.server 8080
# 浏览器访问 http://localhost:8080/chat.html
```

## 模型训练（服装缺陷检测）

原始 YOLO11 基于 COCO 数据集，不包含服装缺陷类别，需要自行微调。

```python
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo11n.pt")
    results = model.train(
        data="datasets/defect.yaml",
        epochs=5,
        imgsz=640,
        batch=8,
        lr0=0.001,
        name="defect_v5",
    )
```

### 已知问题

1. 数据质量与数据量不足会导致检测效果欠佳。
2. 电商客服实际场景中图像质量参差不齐（模糊、遮挡），且"破洞"与破洞牛仔裤等设计元素易混淆。
3. 后续可优先使用 VLM 识别图像问题，并结合实际业务场景优化。

## 技术栈

- **后端**：Python · FastAPI · Uvicorn
- **前端**：Gradio · HTML
- **模型**：SiliconFlow LLM/VLM API · YOLO11 · bge-small-zh
- **RAG**：ChromaDB · sentence-transformers
- **语音**：edge-tts

## 协议

本项目仅供学习交流使用。
