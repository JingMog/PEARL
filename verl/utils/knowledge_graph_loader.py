"""
Knowledge Graph Loader for RL Training.

This module provides utilities to load pre-extracted knowledge graphs
and integrate them into the RL training pipeline.

Usage:
    1. Pre-extract knowledge graphs using extract_knowledge_offline.py
    2. Use KnowledgeGraphLoader to load and cache the knowledge graphs
    3. Access knowledge graphs by question ID during rollout
"""

import json
import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class KnowledgeGraphLoader:
    """
    Loader for pre-extracted knowledge graphs.

    Loads knowledge graphs from a JSONL file and provides fast lookup by question ID.
    """

    def __init__(self, knowledge_graph_path: Optional[str] = None):
        """
        Initialize the knowledge graph loader.

        Args:
            knowledge_graph_path: Path to the JSONL file containing pre-extracted knowledge graphs.
                                  If None, the loader will return empty knowledge graphs.
        """
        self.knowledge_graph_path = knowledge_graph_path
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._loaded = False

        if knowledge_graph_path and os.path.exists(knowledge_graph_path):
            self._load_knowledge_graphs()

    def _load_knowledge_graphs(self) -> None:
        """Load knowledge graphs from file into memory cache."""
        if self._loaded:
            return

        if not self.knowledge_graph_path or not os.path.exists(self.knowledge_graph_path):
            logger.warning(f"Knowledge graph file not found: {self.knowledge_graph_path}")
            self._loaded = True
            return

        logger.info(f"Loading knowledge graphs from {self.knowledge_graph_path}")

        try:
            with open(self.knowledge_graph_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        item = json.loads(line.strip())
                        item_id = str(item.get("id", ""))
                        if item_id and "knowledge_graph" in item:
                            self._cache[item_id] = item["knowledge_graph"]

                        # Also index by question text for fallback matching
                        question = item.get("question", "")
                        if question:
                            # Use first 100 chars as key to avoid memory issues
                            question_key = question[:100].strip()
                            if question_key not in self._cache:
                                self._cache[question_key] = item.get("knowledge_graph", {})
                    except json.JSONDecodeError:
                        continue

            logger.info(f"Loaded {len(self._cache)} knowledge graphs")
            self._loaded = True

        except Exception as e:
            logger.error(f"Error loading knowledge graphs: {e}")
            self._loaded = True

    def get_knowledge_graph(
        self,
        item_id: Optional[str] = None,
        question: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Get knowledge graph by item ID or question text.

        Args:
            item_id: The unique identifier of the question
            question: The question text (used as fallback if ID not found)

        Returns:
            Knowledge graph dict with "nodes" and "edges" keys,
            or empty dict if not found.
        """
        if not self._loaded:
            self._load_knowledge_graphs()

        # Try to find by ID first
        if item_id:
            item_id_str = str(item_id)
            if item_id_str in self._cache:
                return self._cache[item_id_str]

        # Fallback to question text matching
        if question:
            question_key = question[:100].strip()
            if question_key in self._cache:
                return self._cache[question_key]

        # Return empty knowledge graph if not found
        return {"nodes": [], "edges": []}

    def has_knowledge_graph(
        self,
        item_id: Optional[str] = None,
        question: Optional[str] = None
    ) -> bool:
        """
        Check if a knowledge graph exists for the given item.

        Args:
            item_id: The unique identifier of the question
            question: The question text

        Returns:
            True if knowledge graph exists, False otherwise
        """
        kg = self.get_knowledge_graph(item_id, question)
        return len(kg.get("nodes", [])) > 0

    def __len__(self) -> int:
        """Return the number of cached knowledge graphs."""
        if not self._loaded:
            self._load_knowledge_graphs()
        return len(self._cache)

    def clear_cache(self) -> None:
        """Clear the knowledge graph cache."""
        self._cache.clear()
        self._loaded = False


# Global singleton instance for easy access
_global_loader: Optional[KnowledgeGraphLoader] = None


def get_knowledge_graph_loader(knowledge_graph_path: Optional[str] = None) -> KnowledgeGraphLoader:
    """
    Get or create the global knowledge graph loader.

    Args:
        knowledge_graph_path: Path to knowledge graph file. If provided and different
                              from current loader's path, creates a new loader.

    Returns:
        KnowledgeGraphLoader instance
    """
    global _global_loader

    if _global_loader is None or (
        knowledge_graph_path and
        _global_loader.knowledge_graph_path != knowledge_graph_path
    ):
        _global_loader = KnowledgeGraphLoader(knowledge_graph_path)

    return _global_loader


def load_knowledge_graph_for_item(
    item_id: Optional[str] = None,
    question: Optional[str] = None,
    knowledge_graph_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Convenience function to load knowledge graph for a single item.

    Args:
        item_id: The unique identifier of the question
        question: The question text
        knowledge_graph_path: Path to knowledge graph file

    Returns:
        Knowledge graph dict
    """
    loader = get_knowledge_graph_loader(knowledge_graph_path)
    return loader.get_knowledge_graph(item_id, question)
