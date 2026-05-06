import streamlit as st
import os
import json
import datetime
import csv
import io
import re
import hashlib
import threading
from collections import Counter
from llama_index.core import (
    VectorStoreIndex, SimpleDirectoryReader, Settings,
    StorageContext, load_index_from_storage, PromptTemplate,
)
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# ─────────────────────────────────────────────
# 常量 & 全局
# ─────────────────────────────────────────────
DOCS_DIR        = "docs"
STATS_FILE      = "stats.json"
INDEX_DIR       = "index_storage"
INDEX_HASH_FILE = "index_hash.txt"
MAX_CACHE       = 100
MAX_HISTORY_CHARS = 800

_stats_lock = threading.Lock()
os.makedirs(DOCS_DIR, exist_ok=True)
os.makedirs(INDEX_DIR, exist_ok=True)

SYSTEM_PROMPT = """你是一个企业内部知识库助手。请严格基于知识库内容回答问题：
- 如果知识库中没有相关信息，必须回答"知识库中暂无相关信息"
- 不允许使用常识或自身知识补充
- 回答需简洁明确
- 能理解上下文中的代词指代（如"他"、"这个"等）"""

_PRONOUNS = ["他", "她", "它", "他们", "她们", "这个", "那个", "这", "那", "这些", "那些"]
_CONFLICT_KEYWORD_PAIRS = [
    ("必须", "不必须"), ("必须", "无需"), ("必须", "不需要"),
    ("允许", "不允许"), ("允许", "禁止"), ("允许", "不得"),
    ("可以", "不可以"), ("可以", "禁止"), ("可以", "不得"),
]


# ─────────────────────────────────────────────
# 工具函数（IO / hash / stats / cache）
# ─────────────────────────────────────────────
def get_docs_hash():
    h = hashlib.md5()
    for fname in sorted(os.listdir(DOCS_DIR)):
        fpath = os.path.join(DOCS_DIR, fname)
        h.update(fname.encode())
        h.update(str(os.path.getmtime(fpath)).encode())
    return h.hexdigest()

def get_saved_index_hash():
    if os.path.exists(INDEX_HASH_FILE):
        with open(INDEX_HASH_FILE, "r") as f:
            return f.read().strip()
    return None

def save_index_hash(h):
    with open(INDEX_HASH_FILE, "w") as f:
        f.write(h)

def load_stats():
    if os.path.exists(STATS_FILE):
        with open(STATS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"total": 0, "rejected": 0, "questions": [], "doc_hits": {},
            "logs": [], "feedback": {"good": 0, "bad": 0}}

def save_stats(stats):
    with _stats_lock:
        with open(STATS_FILE, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

def get_cached(prompt):
    """缓存永远用原始 prompt 作为 key，与 rewrite 完全无关。"""
    cache = st.session_state.get("query_cache", {})
    key = f"{prompt}||{get_docs_hash()}"
    return cache.get(key)

def set_cached(prompt, value):
    """近似 LRU：命中时刷新顺序，超限时淘汰最旧。"""
    cache = st.session_state.setdefault("query_cache", {})
    key = f"{prompt}||{get_docs_hash()}"
    if key in cache:
        cache.pop(key)
    elif len(cache) >= MAX_CACHE:
        cache.pop(next(iter(cache)))
    cache[key] = value

def confidence_label(score):
    if score >= 0.7: return "🟢 高"
    elif score >= 0.4: return "🟡 中"
    else: return "🔴 低"


# ─────────────────────────────────────────────
# 层① 核心层：纯净检索，输入什么查什么
# ─────────────────────────────────────────────
def init_settings():
    Settings.llm = Groq(model="llama-3.3-70b-versatile", api_key=st.secrets["GROQ_API_KEY"])
    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-zh-v1.5")

def build_index():
    init_settings()
    if not os.listdir(DOCS_DIR):
        return None
    documents = SimpleDirectoryReader(DOCS_DIR).load_data()
    index = VectorStoreIndex.from_documents(documents)
    index.storage_context.persist(persist_dir=INDEX_DIR)
    return index

def load_index():
    init_settings()
    try:
        storage_context = StorageContext.from_defaults(persist_dir=INDEX_DIR)
        return load_index_from_storage(storage_context)
    except Exception:
        return build_index()

def core_query(index, query_str, history_ctx=""):
    """
    核心查询：query_str 只参与向量检索（embedding），
    history 和 system_prompt 通过 text_qa_template 注入 LLM 生成阶段，不污染检索。
    """
    history_block = f"历史提问：\n{history_ctx}\n\n" if history_ctx else ""
    qa_tmpl = PromptTemplate(
        f"{SYSTEM_PROMPT}\n\n"
        f"{history_block}"
        "以下是知识库中检索到的相关内容：\n{context_str}\n\n"
        "问题：{query_str}\n回答："
    )
    qe = index.as_query_engine(text_qa_template=qa_tmpl)
    return qe.query(query_str)


# ─────────────────────────────────────────────
# 层② 检索增强层：rewrite + 双轨 + 历史
# ─────────────────────────────────────────────
def rewrite_with_context(llm, history_prompts, current_prompt):
    """把代词/短句扩展成完整检索句，多重保护防止改坏。"""
    # 保护0：短句含代词 → 改写风险极高，直接回退
    if len(current_prompt) <= 12 and any(p in current_prompt for p in _PRONOUNS):
        return current_prompt

    if not history_prompts:
        if len(current_prompt) >= 10:
            return current_prompt
        prompt_text = (
            f"请将以下口语化问题改写为适合文档检索的完整表达，只输出改写后的问题：\n{current_prompt}"
        )
    else:
        history_text = "\n".join([f"Q{i+1}：{q}" for i, q in enumerate(history_prompts)])
        prompt_text = (
            f"以下是用户的历史提问（按顺序）：\n{history_text}\n\n"
            f"当前问题：{current_prompt}\n\n"
            "请将当前问题结合上下文改写为完整、适合文档检索的独立句子。"
            "要求：补全代词指代、补充缺失主语，只输出改写后的问题，不要解释。"
        )

    result = str(llm.complete(prompt_text)).strip()

    # 保护1：长度比例异常
    ratio = len(result) / max(len(current_prompt), 1)
    if not result or len(result) > 200 or ratio < 0.5 or ratio > 3:
        return current_prompt

    return result

def build_history_prompt(messages, max_turns=5):
    """只取用户原始问题，不含助手回答，避免 token 爆炸。"""
    user_qs = [m["content"] for m in messages if m["role"] == "user"][-max_turns:]
    if not user_qs:
        return ""
    ctx = "\n".join([f"Q{i+1}：{q}" for i, q in enumerate(user_qs)])
    return ctx[-MAX_HISTORY_CHARS:]

def enhanced_query(index, prompt, history_ctx, recent_user_msgs):
    """
    双轨制：同时用原始 prompt 和 rewrite 后的 query 检索，
    取 max_score 更高的结果。rewrite 失败不影响主结果。
    recent_user_msgs: 调用方传入，不在函数内读 session_state（纯函数）。
    """
    retrieval_query = rewrite_with_context(Settings.llm, recent_user_msgs, prompt)

    # 主轨：原始 prompt（永远运行，绝对权威）
    res_main = core_query(index, prompt, history_ctx)
    nodes_main = getattr(res_main, "source_nodes", [])
    score_main = max((n.score or 0) for n in nodes_main) if nodes_main else 0

    # 辅轨：改写 query（只在改写有变化时才运行）
    if retrieval_query != prompt:
        try:
            res_rewrite = core_query(index, retrieval_query, history_ctx)
            nodes_rewrite = getattr(res_rewrite, "source_nodes", [])
            score_rewrite = max((n.score or 0) for n in nodes_rewrite) if nodes_rewrite else 0
            if score_rewrite > score_main:
                return res_rewrite, retrieval_query
        except Exception:
            pass  # 辅轨失败，静默降级到主轨

    return res_main, prompt  # 返回 (response, 实际使用的 query)


# ─────────────────────────────────────────────
# 层③ 结果分析层：冲突 / 置信度 / 拒答（只读结果，不影响检索）
# ─────────────────────────────────────────────
def detect_conflict_fast(source_nodes):
    """规则快筛：数字冲突 + 跨片段反义词对。低质量结果直接跳过。"""
    if len(source_nodes) < 2:
        return False
    if max((n.score or 0) for n in source_nodes) < 0.5:
        return False
    texts = [n.text for n in source_nodes]
    # 数字冲突
    number_sets = [set(re.findall(r"\d+", t)) for t in texts]
    for i in range(len(number_sets)):
        for j in range(i + 1, len(number_sets)):
            if number_sets[i] and number_sets[j] and number_sets[i] != number_sets[j]:
                return True
    # 跨片段反义词对
    for i, t in enumerate(texts):
        for pos, neg in _CONFLICT_KEYWORD_PAIRS:
            if pos in t:
                for j, other in enumerate(texts):
                    if j != i and neg in other:
                        return True
    return False

def post_process(response, max_thresh):
    """从 response 提取分数、来源文本、拒答判断。不调用任何 LLM。"""
    source_nodes = getattr(response, "source_nodes", [])
    scores = [n.score or 0 for n in source_nodes]
    max_score = max(scores) if scores else 0
    is_rejected = max_score < max_thresh

    source_texts = []
    doc_hits = {}
    for node in source_nodes:
        score = node.score or 0
        snippet = node.text[:150].replace("\n", " ")
        source_texts.append(f"{confidence_label(score)} 相关度 {round(score, 3)}：{snippet}...")
        doc_name = node.metadata.get("file_name", "未知文档")
        doc_hits[doc_name] = doc_hits.get(doc_name, 0) + 1

    answer = (
        "知识库中暂无与该问题高度相关的内容，建议联系相关部门确认，或补充相关文档后重试。"
        if (is_rejected and max_score > 0) else str(response)
    )
    return answer, "\n\n".join(source_texts), is_rejected, source_nodes, doc_hits


# ─────────────────────────────────────────────
# UI 组件
# ─────────────────────────────────────────────
def render_feedback(msg_id):
    fb_state = st.session_state.get(f"fb_{msg_id}")
    if fb_state == "good":
        st.caption("✅ 已标记为：满意")
    elif fb_state == "bad":
        st.caption("❌ 已标记为：不满意")
    else:
        fb_col1, fb_col2, _ = st.columns([1, 1, 8])
        with fb_col1:
            if st.button("👍", key=f"good_{msg_id}"):
                stats = load_stats()
                stats["feedback"]["good"] = stats["feedback"].get("good", 0) + 1
                for log in reversed(stats["logs"]):
                    if log.get("msg_id") == msg_id:
                        log["feedback"] = "满意"; break
                save_stats(stats)
                st.session_state[f"fb_{msg_id}"] = "good"
                st.rerun()
        with fb_col2:
            if st.button("👎", key=f"bad_{msg_id}"):
                stats = load_stats()
                stats["feedback"]["bad"] = stats["feedback"].get("bad", 0) + 1
                for log in reversed(stats["logs"]):
                    if log.get("msg_id") == msg_id:
                        log["feedback"] = "不满意"; break
                save_stats(stats)
                st.session_state[f"fb_{msg_id}"] = "bad"
                st.rerun()


# ─────────────────────────────────────────────
# Streamlit 页面
# ─────────────────────────────────────────────
st.set_page_config(page_title="企业知识库问答", page_icon="🏢", layout="wide")
st.title("🏢 企业内部知识库问答")
st.caption("上传企业文档，AI 自动建立知识库并回答问题")

ADMIN_PASSWORD = st.secrets.get("ADMIN_PASSWORD", "admin123")

with st.sidebar:
    if "is_admin" not in st.session_state:
        st.session_state["is_admin"] = False

    if not st.session_state["is_admin"]:
        st.header("🔒 管理员登录")
        pwd = st.text_input("管理员密码", type="password")
        if st.button("登录"):
            if pwd == ADMIN_PASSWORD:
                st.session_state["is_admin"] = True
                st.rerun()
            else:
                st.error("密码错误")
        st.markdown("---")
    else:
        st.success("已登录管理员模式")
        if st.button("退出管理员"):
            st.session_state["is_admin"] = False
            st.rerun()
        st.markdown("---")

    if st.session_state["is_admin"]:
        st.header("📁 文档管理")
        uploaded = st.file_uploader("上传文档", type=["txt", "pdf", "docx"], accept_multiple_files=True)
        if uploaded:
            for f in uploaded:
                with open(os.path.join(DOCS_DIR, f.name), "wb") as out:
                    out.write(f.read())
            st.success(f"已上传 {len(uploaded)} 个文件")
            st.session_state.pop("index", None)
            st.rerun()

        st.markdown("---")
        st.subheader("⚙️ 拒答阈值设置")
        max_thresh = st.slider("最高相关度阈值", 0.0, 1.0,
                               st.session_state.get("max_thresh", 0.3), 0.05)
        st.session_state["max_thresh"] = max_thresh
        st.caption(f"最高相关度 < {max_thresh} 时拒答")
        st.markdown("---")

    st.subheader("📚 当前知识库文档")
    files = os.listdir(DOCS_DIR)
    if not files:
        st.info("暂无文档")
    else:
        for fname in files:
            fpath = os.path.join(DOCS_DIR, fname)
            fsize = os.path.getsize(fpath) // 1024
            mtime = datetime.datetime.fromtimestamp(os.path.getmtime(fpath)).strftime("%m-%d %H:%M")
            cols = st.columns([3, 1, 1]) if st.session_state["is_admin"] else st.columns([4, 1])
            with cols[0]:
                st.write(f"📄 {fname}")
                st.caption(f"{fsize}KB · {mtime}")
            with cols[1]:
                if st.button("预览", key=f"prev_{fname}"):
                    st.session_state["preview_file"] = fname
            if st.session_state["is_admin"] and len(cols) > 2:
                with cols[2]:
                    if st.button("删除", key=f"del_{fname}"):
                        os.remove(fpath)
                        stats = load_stats()
                        stats["doc_hits"].pop(fname, None)
                        save_stats(stats)
                        st.session_state.pop("index", None)
                        st.rerun()

    if st.session_state["is_admin"] and files:
        st.markdown("---")
        if st.button("🔄 重建知识库", type="primary"):
            current_hash = get_docs_hash()
            if current_hash == get_saved_index_hash():
                st.info("文档未变化，无需重建")
            else:
                st.session_state.pop("index", None)
                st.session_state["query_cache"] = {}
                import shutil
                shutil.rmtree(INDEX_DIR, ignore_errors=True)
                os.makedirs(INDEX_DIR, exist_ok=True)
                save_index_hash(current_hash)
                st.rerun()

    if "preview_file" in st.session_state:
        fname = st.session_state["preview_file"]
        fpath = os.path.join(DOCS_DIR, fname)
        st.markdown("---")
        st.subheader(f"预览：{fname}")
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read(500)
            st.text(content + "..." if len(content) == 500 else content)
        except Exception:
            st.warning("该文件格式暂不支持预览")
        if st.button("关闭预览"):
            del st.session_state["preview_file"]
            st.rerun()

    st.markdown("---")
    st.subheader("📊 使用统计")
    stats = load_stats()
    col1, col2 = st.columns(2)
    with col1: st.metric("累计提问", stats["total"])
    with col2: st.metric("拒答次数", stats.get("rejected", 0))

    fb = stats.get("feedback", {"good": 0, "bad": 0})
    col3, col4 = st.columns(2)
    with col3: st.metric("👍 满意", fb.get("good", 0))
    with col4: st.metric("👎 不满意", fb.get("bad", 0))

    if stats["questions"]:
        top = Counter(stats["questions"]).most_common(3)
        st.caption("高频问题（点击直接提问）：")
        for q, c in top:
            label = f"{q[:18]}... × {c}" if len(q) > 18 else f"{q} × {c}"
            if st.button(label, key=f"hotq_{q}"):
                st.session_state["prefill"] = q
                st.rerun()

    if stats["doc_hits"]:
        top_doc = max(stats["doc_hits"], key=stats["doc_hits"].get)
        st.caption(f"最常引用：{top_doc}")

    if st.session_state["is_admin"]:
        st.markdown("---")
        if st.button("🗑️ 清空日志"):
            stats = load_stats()
            stats.update({"logs": [], "total": 0, "rejected": 0,
                          "questions": [], "feedback": {"good": 0, "bad": 0}, "doc_hits": {}})
            save_stats(stats)
            st.session_state["query_cache"] = {}
            st.success("已清空")
            st.rerun()

        if stats.get("logs"):
            output = io.StringIO()
            writer = csv.writer(output)
            writer.writerow(["时间", "问题", "改写后", "回答", "是否拒答", "满意度"])
            for log in stats["logs"]:
                writer.writerow([
                    log.get("time", ""), log.get("question", ""),
                    log.get("rewritten", ""), log.get("answer", "")[:100],
                    log.get("rejected", False), log.get("feedback", "未评价"),
                ])
            st.download_button(
                "导出问答日志 CSV",
                output.getvalue().encode("utf-8-sig"),
                file_name="问答日志.csv", mime="text/csv",
            )


# ─────────────────────────────────────────────
# 主区域
# ─────────────────────────────────────────────
files = os.listdir(DOCS_DIR)
if not files:
    st.warning("请先让管理员上传文档")
    st.stop()

if "index" not in st.session_state:
    with st.spinner("加载知识库中..."):
        st.session_state["index"] = load_index()
    current_hash = get_docs_hash()
    if current_hash != get_saved_index_hash():
        st.session_state["query_cache"] = {}  # 文档变化，旧缓存全部失效
    save_index_hash(current_hash)
    st.success("知识库加载完成")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "query_cache" not in st.session_state:
    st.session_state["query_cache"] = {}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("conflict"):
            st.warning("⚠️ 检测到文档间存在冲突信息，请人工确认。")
        if msg.get("source"):
            with st.expander("📎 参考来源"):
                st.caption(msg["source"])
        if msg["role"] == "assistant" and msg.get("msg_id"):
            render_feedback(msg["msg_id"])

prefill = st.session_state.pop("prefill", "")
prompt = st.chat_input("请输入问题，支持多轮对话") or (prefill if prefill else None)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        max_thresh = st.session_state.get("max_thresh", 0.3)
        msg_id = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")
        has_conflict = False

        # ── 层②：缓存检查（用原始 prompt，与 rewrite 完全无关）──
        cached = get_cached(prompt)
        if cached:
            answer      = cached["answer"]
            source_str  = cached["source_str"]
            is_rejected = cached["is_rejected"]
            used_query  = cached.get("used_query", prompt)
            has_conflict = cached.get("conflict", False)
            st.caption("⚡ 已缓存结果")
        else:
            answer = source_str = ""
            is_rejected = False
            used_query = prompt
            source_nodes_for_conflict = []

            with st.spinner("查询知识库中..."):
                try:
                    history_ctx = build_history_prompt(st.session_state.messages[:-1])
                    user_msgs = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
                    recent_user_msgs = user_msgs[-4:-1]  # 最近3条，不含当前

                    # 层②：增强检索（双轨，rewrite 失败自动降级主轨）
                    response, used_query = enhanced_query(
                        st.session_state["index"], prompt, history_ctx, recent_user_msgs
                    )

                    # 层③：后处理（纯读结果，不调 LLM）
                    answer, source_str, is_rejected, source_nodes_for_conflict, doc_hits = post_process(
                        response, max_thresh
                    )

                    stats = load_stats()
                    stats["total"] += 1
                    if is_rejected:
                        stats["rejected"] = stats.get("rejected", 0) + 1
                    stats["questions"].append(prompt)
                    for doc_name, cnt in doc_hits.items():
                        stats["doc_hits"][doc_name] = stats["doc_hits"].get(doc_name, 0) + cnt
                    stats.setdefault("logs", []).append({
                        "msg_id":    msg_id,
                        "time":      datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "question":  prompt,
                        "rewritten": used_query,
                        "answer":    answer,
                        "rejected":  is_rejected,
                        "feedback":  "未评价",
                    })
                    save_stats(stats)

                    # 先缓存（conflict 暂为 False，后置更新）
                    set_cached(prompt, {
                        "answer":     answer,
                        "source_str": source_str,
                        "is_rejected": is_rejected,
                        "conflict":   False,
                        "used_query": used_query,
                    })

                except Exception as e:
                    answer = "抱歉，AI服务暂时出现问题，请稍后重试。"
                    stats = load_stats()
                    stats.setdefault("logs", []).append({
                        "msg_id":    msg_id,
                        "time":      datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "question":  prompt,
                        "rewritten": prompt,
                        "answer":    f"[ERROR] {str(e)}",
                        "rejected":  False,
                        "feedback":  "异常",
                    })
                    save_stats(stats)

            # ── 先展示答案，不等冲突检测 ──
            st.write(answer)
            if source_str:
                with st.expander("📎 参考来源"):
                    st.caption(source_str)
            render_feedback(msg_id)

            # ── 层③：后置冲突检测（fast规则层，不调LLM）──
            if source_nodes_for_conflict:
                has_conflict = detect_conflict_fast(source_nodes_for_conflict)
                if has_conflict:
                    st.warning("⚠️ 检测到文档间存在冲突信息，请人工确认以下来源后再执行。")

            st.session_state.messages.append({
                "role":    "assistant",
                "content": answer,
                "source":  source_str,
                "conflict": has_conflict,
                "msg_id":  msg_id,
            })
            st.stop()  # 防止缓存命中路径重复 append

        # ── 缓存命中路径的展示 ──
        st.write(answer)
        if source_str:
            with st.expander("📎 参考来源"):
                st.caption(source_str)
        if has_conflict:
            st.warning("⚠️ 检测到文档间存在冲突信息，请人工确认。")
        render_feedback(msg_id)

        st.session_state.messages.append({
            "role":    "assistant",
            "content": answer,
            "source":  source_str,
            "conflict": has_conflict,
            "msg_id":  msg_id,
        })