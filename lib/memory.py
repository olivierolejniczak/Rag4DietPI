"""Conversation memory management"""
import os
import json

class ConversationMemory:
    def __init__(self, file_path=None, max_turns=3):
        if file_path is None:
            file_path = os.environ.get("MEMORY_FILE", "cache/memory.json")
        self.file_path = file_path
        self.max_turns = max_turns
        self.history = []
        self._load()
    
    def _load(self):
        try:
            if os.path.exists(self.file_path):
                with open(self.file_path, 'r') as f:
                    data = json.load(f)
                    self.history = data.get("history", [])[-self.max_turns:]
        except Exception:
            self.history = []
    
    def _save(self):
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
        with open(self.file_path, 'w') as f:
            json.dump({"history": self.history[-self.max_turns:]}, f)
    
    def add_turn(self, query, response):
        self.history.append({
            "query": query,
            "response": response[:500]  # Truncate
        })
        self.history = self.history[-self.max_turns:]
        self._save()
    
    def get_context(self):
        if not self.history:
            return ""
        
        parts = []
        for turn in self.history:
            parts.append(f"Q: {turn['query']}\nA: {turn['response']}")
        
        return "\n\n".join(parts)
    
    def clear(self):
        self.history = []
        self._save()
