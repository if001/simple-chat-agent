from __future__ import annotations
import os
from typing import List, Dict, Any, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class ChromaMemory:
    """
    - 長期記憶：会話から抽出した「記録したい断片」をベクトル化して保存
    - retrieveで関連記憶を引く
    """

    def __init__(
        self,
        persist_dir: str,
        embedding: Embeddings,
    ):
        CHROMA_COLLECTION = os.getenv("MEMORY_CHROMA_COLLECTION", "memories")
        self.vs = Chroma(
            collection_name=CHROMA_COLLECTION,
            embedding_function=embedding,
            persist_directory=persist_dir,
        )

    def add_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        doc = Document(page_content=text, metadata=metadata or {})
        print("save to chroma", text)
        self.vs.add_documents([doc])
        # Chromaは自動永続化の実装が変わることがあるので明示しておくのが安全
        # self.vs.persist()

    def search(
        self, query: str, k: int = 4, where: Optional[dict[str, str]] = None
    ) -> List[Document]:
        return self.vs.similarity_search(query, k=k, filter=where)
