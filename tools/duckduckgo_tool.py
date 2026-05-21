from typing import Optional
from ddgs import DDGS


class DuckDuckGoSearchTool:
    """
    Инструмент для поиска в интернете через DuckDuckGo.
    
    Attributes:
        name: "duckduckgo"
        description: Поиск в интернете через DuckDuckGo
        inputs: {"query": {"type": "string", "description": "Поисковый запрос"}}
    """
    
    name = "duckduckgo"
    description = "Search the internet using DuckDuckGo search engine"
    inputs = {
        "query": {
            "type": "string",
            "description": "Search query"
        },
        "max_results": {
            "type": "integer",
            "description": "Maximum number of results (default: 5)",
            "required": False
        }
    }
    
    def __init__(self, timeout: int = 10):
        self.timeout = timeout
    
    def forward(self, query: str, max_results: int = 5) -> str:
        """
        Поиск в DuckDuckGo.
        
        Args:
            query: Поисковый запрос
            max_results: Максимальное количество результатов (по умолчанию 5)
        
        Returns:
            Строка с результатами поиска
        """
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))
                
                if not results:
                    return "No results found"
                
                formatted = []
                for i, r in enumerate(results, 1):
                    title = r.get('title', 'No title')
                    url = r.get('href', 'No URL')
                    body = r.get('body', 'No description')
                    formatted.append(f"{i}. {title}\n   URL: {url}\n   {body}")
                
                return "\n\n".join(formatted)
                
        except Exception as e:
            return f"Search error: {str(e)}"


def create_duckduckgo_tool(timeout: int = 10) -> DuckDuckGoSearchTool:
    """Фабричная функция для создания инструмента DuckDuckGo"""
    return DuckDuckGoSearchTool(timeout=timeout)
