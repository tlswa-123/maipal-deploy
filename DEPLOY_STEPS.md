# 部署步骤手册（第一次做不会出错版）

## 📋 准备

你已经做过：
- ✅ 注册了 Render 账号（用 GitHub 登录）
- ✅ 有一份 CodeBuddy API Key（`ck_xxxxx.xxxxx`）

---

## 🎯 步骤

### Step 1：代码已经推到 GitHub 新仓库 `maipal-deploy`

我帮你做完了。仓库地址：

**https://github.com/tlswa-123/maipal-deploy**

（如果你去看，应该能看到 `chat-service/`、`tcm-service/`、`render.yaml`、`README.md` 这些）

---

### Step 2：登录 Render

打开 https://dashboard.render.com

如果是新账号，应该看到空白的 Dashboard。

---

### Step 3：创建 Blueprint

1. 右上角点 **New +**
2. 下拉菜单选 **Blueprint**
3. 页面上会让你选 GitHub 仓库
4. 如果第一次用 Render 连 GitHub，会弹出授权页：
   - 点 **Configure GitHub App**
   - 授权 Render 访问你的 `maipal-deploy` 仓库（只给这一个就行）
   - 回到 Render 页面
5. 选 `tlswa-123/maipal-deploy`
6. 点 **Connect**

---

### Step 4：Render 读取配置

Render 会自动发现 `render.yaml` 并显示要创建的东西：

```
✓ Blueprint: maipal-deploy
  Services:
    • maipal-chat  (Web Service, Node)
    • maipal-tcm   (Web Service, Python)
  Databases:
    • maipal-db    (PostgreSQL)
```

**给 Blueprint 起个名字**（随意，比如 `maipal-demo`）

---

### Step 5：填环境变量

页面下方会让你填 **secret 环境变量**。有一个：

| 变量 | 填什么 |
|------|-------|
| `CODEBUDDY_API_KEY` | 你的 Claw API Key（`ck_fi5qn7671o8w.xxxxxx`） |

填完点 **Apply Blueprint** / **Create Blueprint**

---

### Step 6：等构建

Render 开始一起构建 3 个资源：

- `maipal-db`：秒建
- `maipal-tcm`：**10-15 分钟**（装 MediaPipe + Parselmouth 慢）
- `maipal-chat`：1-2 分钟（Node 快）

你可以在页面上点进 `maipal-tcm` 看实时日志。

**关键日志**：看到这行就是成功了：
```
✅ 面诊分析器初始化完成
✅ 舌诊分析器初始化完成
✅ 闻诊分析器初始化完成
🚀 中医智能诊断平台API启动中... (port 10000)
INFO: Application startup complete.
INFO: Uvicorn running on http://0.0.0.0:10000
```

chat 服务看到这行：
```
🏥 脉大夫问诊系统已启动 (port 10000)
   TCM 后端: https://maipal-tcm-xxxx.onrender.com
   API Key: 已配置
   数据库: 已连接
```

---

### Step 7：拿到域名

回到 Render Dashboard，点 `maipal-chat`，页面顶部有个链接：

```
https://maipal-chat-xxxx.onrender.com
```

**这就是你给用户的链接**。

---

### Step 8：自测

打开链接：

1. 看到脉大夫开场白 ✅
2. 打一句话 `你好`，看到流式回复 ✅
3. 聊几轮等它说"让我看看您的气色"，弹出摄像头 ✅
4. 等它说"请朗读这句话"，弹出录音框 ✅

---

## 🛠️ 常见问题

### 构建失败：`maipal-tcm` 编译卡死在 mediapipe

- 打开 `maipal-tcm` 的 **Settings** → **Plan**
- 升级到 **Starter ($7/月 / 512MB)**——还是 512MB 但有 CPU 优先级
- 或 **Standard ($25/月 / 2GB)**——最稳
- Redeploy

### `maipal-chat` 能打开但回复不了

- 控制台点 `maipal-chat` → **Environment**
- 检查 `CODEBUDDY_API_KEY` 是否正确
- 点 **Manual Deploy** → **Deploy latest commit**

### 打开链接转圈 30 秒

- 正常。免费档冷启动。
- 给用户之前自己先开一下预热。

### 望诊/闻诊失败："服务未就绪"

- 说明 `maipal-chat` 连不上 `maipal-tcm`
- 检查 chat 的环境变量 `TCM_BACKEND_URL` 是否像 `https://maipal-tcm-xxxx.onrender.com`
- 如果是 `http://127.0.0.1:8000` 就是没注入成功，手动改成 tcm 服务的完整 URL

---

## 🗄️ 看对话记录

Render Dashboard → `maipal-db` → **Connect** 标签：

点 **External Connection** 下面的 `psql` 命令，复制到你本地终端跑：

```bash
psql postgres://maipal:xxx@xxx.render.com/maipal
```

进去后：

```sql
-- 最近 20 条对话
SELECT session_id, role, LEFT(content, 80) AS msg, created_at
FROM conversations
ORDER BY created_at DESC
LIMIT 20;

-- 每个 session 聊了多少轮
SELECT session_id, COUNT(*) AS turns, MIN(created_at), MAX(created_at)
FROM conversations
GROUP BY session_id
ORDER BY turns DESC;

-- 每种望/闻诊触发次数
SELECT kind, COUNT(*) FROM diagnosis_events GROUP BY kind;
```

---

## 🛑 Demo 结束后

1. 不想用了：**Settings** → **Delete Service**（3 个资源都删）
2. 想先暂停省资源：**Suspend Service**
3. API Key 如果泄露：登录 CodeBuddy 控制台吊销重发
