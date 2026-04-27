# 脉大夫问诊系统 - Render 部署版

**一键部署**，给 Demo 用户调研用。

## 🏗️ 架构

```
用户浏览器
    ↓ HTTPS
┌─────────────────────────────┐
│  maipal-chat (Node)         │  ← 对话后端 + 前端
│  /                          │
│  /api/chat       (流式对话) │
│  /api/opening    (开场白)   │
│  /api/diagnosis/* (代理)    │
└────────┬──────────┬─────────┘
         │          │
         ↓          ↓
  ┌────────────┐  ┌────────────────┐
  │ Claw API   │  │  maipal-tcm    │
  │ (官方)     │  │  (Python)      │
  └────────────┘  │  望/闻诊分析   │
                  └────────────────┘
                         ↓
                  ┌──────────────┐
                  │ maipal-db    │
                  │ PostgreSQL   │
                  │ (对话记录)   │
                  └──────────────┘
```

## 📁 目录结构

```
deploy/
├── render.yaml             # Render Blueprint（一键部署配置）
├── README.md               # 本文件
├── chat-service/           # 对话网关 + 前端（Node.js）
│   ├── server.js
│   ├── package.json
│   ├── persona.md
│   └── public/index.html
└── tcm-service/            # 望闻诊分析（Python + Parselmouth + MediaPipe）
    ├── app.py
    ├── face_diagnosis.py
    ├── tongue_diagnosis.py
    ├── voice_diagnosis.py
    └── requirements.txt
```

## 🚀 一键部署步骤

### 第 1 步：把这个目录推到 GitHub

（如果还没推，见 DEPLOY_STEPS.md）

### 第 2 步：在 Render 创建 Blueprint

1. 登录 https://dashboard.render.com
2. 右上角 **New** → **Blueprint**
3. 选择你的 GitHub 仓库（含此 `deploy/` 目录）
4. Render 会自动读取 `render.yaml` 并展示要创建的资源：
   - `maipal-db`（PostgreSQL，免费档）
   - `maipal-tcm`（Python Web Service，免费档）
   - `maipal-chat`（Node Web Service，免费档）
5. 点 **Apply**

### 第 3 步：填入 API Key

Blueprint 创建的过程中，`maipal-chat` 会让你填写 `CODEBUDDY_API_KEY`：
- 这是**你自己的 CodeBuddy Claw API Key**
- 格式：`ck_xxxxx.xxxxx`
- 填上保存即可

### 第 4 步：等待构建

- 首次构建要 **10-15 分钟**（Python 依赖装 MediaPipe/Parselmouth 比较慢）
- 构建完成后会得到两个域名：
  - 对话：`https://maipal-chat-xxxx.onrender.com` ← **给用户用这个**
  - 后端：`https://maipal-tcm-xxxx.onrender.com` ← 不需要直接访问

### 第 5 步：测试

打开 `https://maipal-chat-xxxx.onrender.com`：
- 能看到脉大夫界面 ✅
- 聊两句能收到回复 ✅
- 触发望诊会要摄像头权限 ✅
- 触发闻诊会要麦克风权限 ✅

## 🗄️ 查看对话记录

在 Render 控制台：
1. 点 `maipal-db` 数据库
2. **Connect** → **External Connection** 拿到 psql 命令
3. 本地跑：
```sql
SELECT session_id, role, LEFT(content, 50) AS preview, created_at
FROM conversations
ORDER BY created_at DESC
LIMIT 20;
```

## ⚠️ 注意

- **免费档 15 分钟没访问会休眠**，下次打开要等 30-60 秒冷启动
- **Python 服务免费档只有 512MB 内存**，MediaPipe + Parselmouth 加起来刚好够用；如果 OOM 崩，把 `maipal-tcm` 升到 Starter 档 ($7/月)
- **PostgreSQL 免费档 90 天不访问会被删**，定期查看一下
- **CodeBuddy API 会消耗你的账户余额**，每条消息都在花钱；Demo 结束后记得把链接收回来
