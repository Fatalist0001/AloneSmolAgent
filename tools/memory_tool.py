from smolagents import Tool
from memory import SimpleVectorMemory


class MemoryAddTool(Tool):
    """Добавление информации в память"""
    name = "memory_add"
    description = "Add information to long-term memory for future retrieval"

    inputs = {
        "text": {"type": "string", "description": "Text to store in memory"},
        "category": {
            "type": "string",
            "description": "Category tag for the information",
            "default": "general",
            "nullable": True
        }
    }

    output_type = "string"

    def __init__(self, memory: SimpleVectorMemory):
        super().__init__()
        self.memory = memory

    def forward(self, text: str, category: str = "general") -> str:
        doc_id = self.memory.add(text, {"category": category})
        return f"Added to memory with ID {doc_id}"


class MemorySearchTool(Tool):
    """Поиск информации в памяти"""
    name = "memory_search"
    description = "Search for relevant information in long-term memory"

    inputs = {
        "query": {"type": "string", "description": "Search query"},
        "top_k": {
            "type": "integer",
            "description": "Number of results to return",
            "default": 3,
            "nullable": True
        }
    }

    output_type = "string"

    def __init__(self, memory: SimpleVectorMemory):
        super().__init__()
        self.memory = memory

    def forward(self, query: str, top_k: int = 3) -> str:
        results = self.memory.search(query, top_k=top_k)
        if not results:
            return "No relevant information found in memory"
        
        formatted = []
        for r in results:
            formatted.append(f"[ID:{r['id']}] (similarity: {r['similarity']:.2f}) {r['text']}")
        return "\n".join(formatted)


def create_memory_tools(memory: SimpleVectorMemory):
    return [MemoryAddTool(memory), MemorySearchTool(memory)]
