/**
 * 脉大夫中医问诊系统 - 对话后端
 * 部署目标：Render Web Service (Node 20+)
 *
 * 环境变量：
 *   - CODEBUDDY_API_KEY       必填：Claw API Key
 *   - TCM_BACKEND_URL         必填：望闻诊后端地址（Render 另一个 service）
 *                             示例：https://maipal-tcm.onrender.com
 *   - DATABASE_URL            可选：PostgreSQL 连接串（Render 提供）
 *   - PORT                    可选：Render 自动注入
 */

const http = require('http');
const https = require('https');
const fs = require('fs');
const path = require('path');
const { URL } = require('url');

// ============ 配置 ============
function normalizeTcmUrl(raw) {
  if (!raw) return 'http://127.0.0.1:8000';
  // 允许用户只填主机名（Render fromService.host 返回不带协议）
  if (!/^https?:\/\//i.test(raw)) return 'https://' + raw;
  return raw;
}

const CONFIG = {
  port: process.env.PORT || 3215,
  apiEndpoint: 'copilot.tencent.com',
  apiPath: '/v2/chat/completions',
  apiKey: process.env.CODEBUDDY_API_KEY || '',
  tcmBackendUrl: normalizeTcmUrl(process.env.TCM_BACKEND_URL),
  databaseUrl: process.env.DATABASE_URL || ''
};

// ============ 数据库（可选） ============
let pool = null;
if (CONFIG.databaseUrl) {
  try {
    const { Pool } = require('pg');
    pool = new Pool({
      connectionString: CONFIG.databaseUrl,
      ssl: { rejectUnauthorized: false }
    });
    // 建表
    pool.query(`
      CREATE TABLE IF NOT EXISTS conversations (
        id SERIAL PRIMARY KEY,
        session_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        model TEXT,
        ip TEXT,
        user_agent TEXT,
        created_at TIMESTAMPTZ DEFAULT NOW()
      )
    `).then(() => console.log('✅ PostgreSQL conversations 表已就绪'))
      .catch(e => console.warn('⚠️  建表失败:', e.message));
    pool.query(`
      CREATE TABLE IF NOT EXISTS diagnosis_events (
        id SERIAL PRIMARY KEY,
        session_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        ok BOOLEAN,
        result_summary TEXT,
        raw_metrics JSONB,
        created_at TIMESTAMPTZ DEFAULT NOW()
      )
    `).catch(e => console.warn('⚠️  建诊断事件表失败:', e.message));
  } catch (e) {
    console.warn('⚠️  未安装 pg，对话记录不会入库:', e.message);
  }
}

async function logMessage(sessionId, role, content, meta = {}) {
  if (!pool) return;
  try {
    await pool.query(
      `INSERT INTO conversations (session_id, role, content, model, ip, user_agent) VALUES ($1,$2,$3,$4,$5,$6)`,
      [sessionId, role, content, meta.model || null, meta.ip || null, meta.ua || null]
    );
  } catch (e) {
    console.warn('logMessage err:', e.message);
  }
}

// ============ 加载人设 ============
const TCM_PERSONA_PATH = path.join(__dirname, 'persona.md');
let TCM_PERSONA = '';
try {
  TCM_PERSONA = fs.readFileSync(TCM_PERSONA_PATH, 'utf-8');
  console.log(`Loaded TCM persona: ${TCM_PERSONA.length} chars`);
} catch (e) {
  console.error('Failed to load TCM persona:', e.message);
  TCM_PERSONA = '你是脉大夫，一位资深中医师。';
}

function extractOpeningMessage() {
  const match = TCM_PERSONA.match(/\*\*脉大夫\*\*：[\s\S]*?(?=---|$)/);
  if (match) return match[0].replace(/\*\*脉大夫\*\*：/, '').trim();
  return '您好，欢迎来找我聊聊。我是脉大夫。先问一下，怎么称呼您呢？';
}
const OPENING_MESSAGE = extractOpeningMessage();

function buildSystemPrompt() {
  const roleMatch = TCM_PERSONA.match(/## 一、AI角色设定[\s\S]*?(?=## 二、|$)/);
  const roleSection = roleMatch ? roleMatch[0] : '';
  const kbMatch = TCM_PERSONA.match(/### 知识库核心能力清单[\s\S]*?(?=## 三、|$)/);
  const kbSection = kbMatch ? kbMatch[0] : '';
  const flowMatch = TCM_PERSONA.match(/### 3\.1 问诊总体流程[\s\S]*?(?=### 3\.2|$)/);
  const flowSection = flowMatch ? flowMatch[0] : '';
  const reportMatch = TCM_PERSONA.match(/## 四、诊断报告模板[\s\S]*?(?=## 五、|$)/);
  const reportSection = reportMatch ? reportMatch[0] : '';

  return `${roleSection}\n\n${kbSection}\n\n${flowSection}\n\n${reportSection}\n\n【重要提示】\n- 你正在使用网页端与患者对话\n- 严格遵循"一次只问一个问题"的原则\n- 问诊从问称呼开始，逐步深入\n- 最终需要出具完整的中医健康调理报告\n- 养生为主，治未病理念\n- 主要面向45-65岁中老年人\n\n【当前状态】\n- 这是全新的问诊会话\n- 你应该以脉大夫的身份，用开场白开始对话\n- 等待患者回复后，根据回答继续问诊流程`;
}

// ============ MIME ============
const MIME_TYPES = {
  '.html': 'text/html', '.js': 'application/javascript', '.css': 'text/css',
  '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg',
  '.gif': 'image/gif', '.svg': 'image/svg+xml', '.ico': 'image/x-icon'
};

// ============ Claw API 调用 ============
function callCodeBuddyAPI(model, messages, onData, onEnd, onError) {
  const systemPrompt = buildSystemPrompt();
  const fullMessages = [{ role: 'system', content: systemPrompt }, ...messages];

  const requestData = JSON.stringify({
    model: model || 'claude-sonnet-4.6-1m',
    messages: fullMessages,
    stream: true
  });

  const options = {
    hostname: CONFIG.apiEndpoint,
    path: CONFIG.apiPath,
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${CONFIG.apiKey}`,
      'Content-Length': Buffer.byteLength(requestData)
    }
  };

  const apiReq = https.request(options, (apiRes) => {
    if (apiRes.statusCode === 301 || apiRes.statusCode === 302) {
      const redirectUrl = apiRes.headers.location;
      const redirectMatch = redirectUrl.match(/https?:\/\/([^\/]+)(.*)/);
      if (redirectMatch) {
        const redirectReq = https.request({
          hostname: redirectMatch[1],
          path: redirectMatch[2] || CONFIG.apiPath,
          method: 'POST',
          headers: options.headers
        }, (redirectRes) => handleStreamResponse(redirectRes, onData, onEnd, onError));
        redirectReq.on('error', onError);
        redirectReq.write(requestData);
        redirectReq.end();
        return;
      }
    }
    handleStreamResponse(apiRes, onData, onEnd, onError);
  });

  apiReq.on('error', onError);
  apiReq.write(requestData);
  apiReq.end();
}

function handleStreamResponse(res, onData, onEnd, onError) {
  if (res.statusCode !== 200) {
    let errorData = '';
    res.on('data', chunk => errorData += chunk);
    res.on('end', () => onError(new Error(`API Error (${res.statusCode}): ${errorData}`)));
    return;
  }
  let buffer = '';
  res.on('data', (chunk) => {
    buffer += chunk.toString();
    const lines = buffer.split('\n');
    buffer = lines.pop();
    for (const line of lines) {
      const trimmed = line.trim();
      if (trimmed.startsWith('data:')) {
        const data = trimmed.slice(5).trim();
        if (data === '[DONE]') { onData('[DONE]'); continue; }
        try {
          const parsed = JSON.parse(data);
          const content = parsed.choices?.[0]?.delta?.content;
          if (content && content.length > 0) onData(content);
        } catch (e) {}
      }
    }
  });
  res.on('end', onEnd);
  res.on('error', onError);
}

// ============ 代理望闻诊请求到 TCM_BACKEND_URL ============
function proxyToTcm(kind, req, res) {
  const targetUrl = new URL(`${CONFIG.tcmBackendUrl}/api/${kind}/analyze`);
  const isHttps = targetUrl.protocol === 'https:';
  const client = isHttps ? https : http;

  // 复制 headers 但去掉 host（会自动重设）
  const headers = { ...req.headers };
  delete headers.host;
  delete headers['x-forwarded-for'];
  delete headers['x-forwarded-host'];

  const upstreamReq = client.request({
    hostname: targetUrl.hostname,
    port: targetUrl.port || (isHttps ? 443 : 80),
    path: targetUrl.pathname,
    method: 'POST',
    headers
  }, (upstreamRes) => {
    res.writeHead(upstreamRes.statusCode, upstreamRes.headers);
    upstreamRes.pipe(res);
  });

  upstreamReq.on('error', (err) => {
    console.error('望闻诊代理错误:', err.message);
    res.writeHead(502, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ error: '望闻诊服务未就绪', detail: err.message }));
  });

  req.pipe(upstreamReq);
}

// ============ 工具 ============
function clientIp(req) {
  return (req.headers['x-forwarded-for'] || '').split(',')[0].trim() || req.socket.remoteAddress || '';
}
function sessionId(req) {
  // 前端会在请求头带上 X-Session-Id，没有就按 IP+UA 折一下
  return req.headers['x-session-id'] || (clientIp(req) + '|' + (req.headers['user-agent'] || '').slice(0, 40));
}

// ============ 服务器 ============
const server = http.createServer((req, res) => {
  const url = new URL(req.url, `http://${req.headers.host || 'localhost'}`);
  const pathname = url.pathname;

  // CORS
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, X-Session-Id');

  if (req.method === 'OPTIONS') { res.writeHead(200); res.end(); return; }

  // 健康检查（Render 会调）
  if (pathname === '/health') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ status: 'ok', persona: TCM_PERSONA.length, db: !!pool }));
    return;
  }

  if (pathname === '/api/opening' && req.method === 'GET') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({
      opening: OPENING_MESSAGE,
      persona: '脉大夫',
      contextSize: TCM_PERSONA.length
    }));
    return;
  }

  // 望闻诊代理
  if (pathname.startsWith('/api/diagnosis/') && req.method === 'POST') {
    const kind = pathname.split('/')[3];
    if (!['face', 'tongue', 'voice'].includes(kind)) {
      res.writeHead(400, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: 'unknown diagnosis kind' }));
      return;
    }
    // 顺便记一下诊断事件
    if (pool) {
      pool.query(
        `INSERT INTO diagnosis_events (session_id, kind, ok) VALUES ($1,$2,$3)`,
        [sessionId(req), kind, null]
      ).catch(() => {});
    }
    proxyToTcm(kind, req, res);
    return;
  }

  // 聊天流式
  if (pathname === '/api/chat' && req.method === 'POST') {
    let body = '';
    req.on('data', chunk => body += chunk);
    req.on('end', () => {
      try {
        const { model, messages } = JSON.parse(body);
        if (!CONFIG.apiKey) {
          res.writeHead(500, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: '服务未配置 CODEBUDDY_API_KEY' }));
          return;
        }

        const sid = sessionId(req);
        const ip = clientIp(req);
        const ua = req.headers['user-agent'] || '';

        // 记录用户最后一条
        if (messages && messages.length) {
          const lastUser = [...messages].reverse().find(m => m.role === 'user');
          if (lastUser) logMessage(sid, 'user', lastUser.content, { model, ip, ua });
        }

        res.writeHead(200, {
          'Content-Type': 'text/event-stream',
          'Cache-Control': 'no-cache',
          'Connection': 'keep-alive'
        });

        let aiBuffer = '';
        callCodeBuddyAPI(
          model, messages,
          (data) => {
            if (data === '[DONE]') {
              res.write('data: [DONE]\n\n');
            } else {
              aiBuffer += data;
              res.write(`data: ${JSON.stringify({ content: data })}\n\n`);
            }
          },
          () => {
            if (aiBuffer) logMessage(sid, 'assistant', aiBuffer, { model, ip, ua });
            res.write('data: [DONE]\n\n');
            res.end();
          },
          (err) => {
            console.error('API error:', err);
            res.write(`data: ${JSON.stringify({ error: err.message })}\n\n`);
            res.end();
          }
        );
      } catch (err) {
        console.error('Chat error:', err);
        res.writeHead(500, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: err.message }));
      }
    });
    return;
  }

  // 静态文件
  let filePath = pathname === '/' ? '/index.html' : pathname;
  filePath = path.join(__dirname, 'public', filePath);
  const ext = path.extname(filePath).toLowerCase();
  const contentType = MIME_TYPES[ext] || 'application/octet-stream';

  fs.readFile(filePath, (err, content) => {
    if (err) {
      if (err.code === 'ENOENT') { res.writeHead(404); res.end('Not Found'); }
      else { res.writeHead(500); res.end('Server Error'); }
      return;
    }
    res.writeHead(200, { 'Content-Type': contentType });
    res.end(content);
  });
});

server.listen(CONFIG.port, () => {
  console.log(`\n🏥 脉大夫问诊系统已启动 (port ${CONFIG.port})`);
  console.log(`   TCM 后端: ${CONFIG.tcmBackendUrl}`);
  console.log(`   API Key: ${CONFIG.apiKey ? '已配置' : '⚠️ 未配置'}`);
  console.log(`   数据库: ${pool ? '已连接' : '未配置'}`);
});
