"""RID-GPT: a native RIDPy autoregressive language model."""

from .config import GPTConfig
from .model import GPTLanguageModel
from .chat import ChatResponse, ChatSource, RIDChatbot
from .web_search import TavilySearchProvider, WebSearchConfigurationError, WebSearchError
from .tokenizer import BPETokenizer, ByteTokenizer

__version__ = "0.1.0"

__all__ = ("GPTConfig", "GPTLanguageModel", "ByteTokenizer", "BPETokenizer", "RIDChatbot", "ChatResponse", "ChatSource", "TavilySearchProvider", "WebSearchError", "WebSearchConfigurationError", "__version__")
