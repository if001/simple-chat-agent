# README
LangChain の `create_agent` の使ったシンプルなagent

## 環境
* Python 3.11+
* uv（推奨）または pip
* Ollama（ローカルLLM）
* ChromaDB

## インストール

uv を利用する場合：

```bash
uv sync
```

pip の場合：

```bash
pip install -r requirements.txt
```

---

## 環境変数

### LLM設定

```bash
export OLLAMA_BASE_URL=http://localhost:11434
export OLLAMA_CHAT_MODEL=qwen2.5:14b-instruct
export OLLAMA_EMBED_MODEL=nomic-embed-text
```

### 軽量LLM（prepare系用）

```bash
export SMALL_OLLAMA_MODEL=qwen2.5:3b-instruct
```

### Chroma

```bash
export CHROMA_DIR=./data/chroma
export CHROMA_COLLECTION=memories
```

## ツール一覧
## memory
### prepare_memory

* 軽量LLMで保存用テキストを生成
* 1件の「再利用可能な記憶」に整形

### remember

* 加工済み text を長期記憶へ保存

### prepare_recall_query

* 検索向けの短い query に整形

### recall

* ベクトル検索で記憶取得

## 検索
### prepare_search_query

* Web検索向けキーワード生成

### web_search

* Web検索（実装は外部APIに委譲）


## 計画
### prepare_plan_request

* 生タスクを計画向けに正規化

### plan_tool

* 複数ツール実行を前提としたJSON形式の計画生成
* success_check / fallback を含む

# 実行方法

```bash
sh run.sh
```
