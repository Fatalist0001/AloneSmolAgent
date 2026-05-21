import requests
import json
import os
from typing import List, Dict
import math


class SimpleVectorMemory:
    """Лёгкая векторная память с использованием Ollama embeddings для RAG"""
    
    def __init__(self, embedding_model: str = "embeddinggemma", db_path: str = "memory_db.json"):
        self.embedding_model = embedding_model
        self.db_path = db_path
        self.ollama_api = "http://localhost:11434"
        self.documents: List[Dict] = []
        self._load()
    
    def _load(self):
        """Загрузка базы из файла"""
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, "r") as f:
                    self.documents = json.load(f)
            except:
                self.documents = []
    
    def _save(self):
        """Сохранение базы в файл"""
        with open(self.db_path, "w") as f:
            json.dump(self.documents, f, ensure_ascii=False, indent=2)
    
    def _get_embedding(self, text: str) -> List[float]:
        """Получение эмбеддинга через Ollama API"""
        response = requests.post(
            f"{self.ollama_api}/api/embeddings",
            json={"model": self.embedding_model, "prompt": text},
            timeout=30
        )
        response.raise_for_status()
        return response.json()["embedding"]
    
    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """Косинусное сходство двух векторов"""
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0
        return dot / (norm_a * norm_b)
    
    def add(self, text: str, metadata: dict = None):
        """Добавление документа в память"""
        embedding = self._get_embedding(text)
        doc = {
            "text": text,
            "embedding": embedding,
            "metadata": metadata or {}
        }
        self.documents.append(doc)
        self._save()
        return len(self.documents) - 1
    
    def search(self, query: str, top_k: int = 3, threshold: float = 0.3) -> List[Dict]:
        """Поиск похожих документов"""
        query_embedding = self._get_embedding(query)
        
        results = []
        for i, doc in enumerate(self.documents):
            similarity = self._cosine_similarity(query_embedding, doc["embedding"])
            if similarity >= threshold:
                results.append({
                    "id": i,
                    "text": doc["text"],
                    "metadata": doc["metadata"],
                    "similarity": similarity
                })
        
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]
    
    def clear(self):
        """Очистка памяти"""
        self.documents = []
        self._save()
    
    def __len__(self):
        return len(self.documents)
