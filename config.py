import os
from pathlib import Path
from pydantic_settings import BaseSettings
from loguru import logger
import sys

class Settings(BaseSettings):
    # API Keys - GEMINI ONLY
    GEMINI_API_KEY: str
    
    # Server Configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 1
    
    # Model Configuration - LARGE CONTEXT OPTIMIZED
    GEMINI_MODEL: str = "gemini-1.5-pro"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    SPACY_MODEL: str = "en_core_web_sm"
    
    # Performance Settings - LARGE CONTEXT
    MAX_CONTEXT_CHARS: int = 800000
    MAX_CONCURRENT_GEMINI: int = 1
    
    # Rate Limiting Settings - OPTIMIZED FOR LARGE CONTEXT
    GEMINI_RPM_LIMIT: int = 15
    GEMINI_TPM_LIMIT: int = 1000000
    REQUEST_DELAY: float = 0.5
    
    # Cache Settings
    CACHE_DIR: str = "./cache"
    MAX_MEMORY_CACHE_SIZE: int = 1048576000
    MAX_MEMORY_CACHE_ITEMS: int = 100
    CACHE_TTL: int = 3600
    
    # Document Processing
    MAX_FILE_SIZE: int = 50 * 1024 * 1024
    SUPPORTED_FORMATS: list = ['.pdf', '.docx', '.doc']
    
    # Competition Settings - INCLUDING NEW LARGE CONTEXT SETTINGS
    DISABLE_CACHE_FOR_COMPETITION: bool = True
    USE_LARGE_CONTEXT: bool = True  # NEW FIELD
    RELAXED_PROMPT_MODE: bool = True  # NEW FIELD
    
    class Config:
        env_file = ".env"
        case_sensitive = True
        
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.validate_api_keys()
    
    def validate_api_keys(self):
        """Validate Gemini API key"""
        if not self.GEMINI_API_KEY or self.GEMINI_API_KEY == "your_actual_gemini_api_key_here":
            logger.error("🚨 GEMINI_API_KEY not set or invalid in .env file!")
            logger.error("Get your key from: https://makersuite.google.com/app/apikey")
            sys.exit(1)
        
        if len(self.GEMINI_API_KEY) < 30:
            logger.error("🚨 GEMINI_API_KEY appears to be invalid (too short)")
            sys.exit(1)
        
        if not self.GEMINI_API_KEY.startswith('AIzaSy'):
            logger.warning("⚠️ GEMINI_API_KEY doesn't start with 'AIzaSy' - might be invalid")
        
        logger.info("✅ Gemini API key validation passed")
        
        # Log large context mode
        if self.USE_LARGE_CONTEXT:
            logger.info("🚀 Large context mode enabled (2M tokens)")
        
        if self.RELAXED_PROMPT_MODE:
            logger.info("🎯 Relaxed prompt mode enabled (cheat code mode)")

# Global settings instance
try:
    settings = Settings()
except Exception as e:
    logger.error(f"❌ Failed to load configuration: {e}")
    logger.error("Please check your .env file and Gemini API key")
    sys.exit(1)

# Configure logging
os.makedirs("logs", exist_ok=True)
logger.add(
    "logs/hackrx_{time:YYYY-MM-DD}.log",
    rotation="1 day",
    retention="7 days",
    level="INFO",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}"
)

logger.info("🚀 Large context configuration loaded successfully")
logger.info(f"🔑 Gemini API Key: {settings.GEMINI_API_KEY[:10]}...")
logger.info(f"📏 Context Window: {settings.MAX_CONTEXT_CHARS:,} chars")
logger.info(f"🤖 Model: {settings.GEMINI_MODEL}")