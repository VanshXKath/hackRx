import asyncio
import hashlib
import time
from typing import Dict, Any, Optional
import diskcache
import orjson
from loguru import logger
import os
from pathlib import Path
from config import settings

class AdvancedCacheManager:
    def __init__(self, cache_dir: str = None):
        self.cache_dir = Path(cache_dir or settings.CACHE_DIR)
        self.cache_dir.mkdir(exist_ok=True)
        
        # Multi-layer caching
        self.memory_cache = {}  # L1: In-memory (fastest)
        self.disk_cache = diskcache.Cache(str(self.cache_dir / "disk_cache"))  # L2: Disk (persistent)
        
        # Cache statistics
        self.stats = {
            'memory_hits': 0,
            'disk_hits': 0,
            'misses': 0,
            'memory_size': 0,
            'disk_size': 0
        }
        
        # Memory cache limits
        self.max_memory_items = settings.MAX_MEMORY_CACHE_ITEMS
        self.max_memory_size = settings.MAX_MEMORY_CACHE_SIZE
        self.ttl = settings.CACHE_TTL
        
    def _generate_cache_key(self, prefix: str, data: Any) -> str:
        """Generate consistent cache key"""
        if isinstance(data, dict):
            # Sort dict keys for consistent hashing
            data_str = orjson.dumps(data, option=orjson.OPT_SORT_KEYS).decode()
        else:
            data_str = str(data)
        
        hash_obj = hashlib.sha256(data_str.encode())
        return f"{prefix}:{hash_obj.hexdigest()[:16]}"
    
    def _estimate_memory_size(self, obj: Any) -> int:
        """Estimate memory size of an object"""
        if isinstance(obj, str):
            return len(obj.encode('utf-8'))
        elif isinstance(obj, (dict, list)):
            return len(orjson.dumps(obj))
        else:
            return len(str(obj).encode('utf-8'))
    
    def _cleanup_memory_cache(self):
        """Clean up memory cache if it exceeds limits"""
        if len(self.memory_cache) <= self.max_memory_items and self.stats['memory_size'] <= self.max_memory_size:
            return
        
        # Sort by last access time and remove oldest
        items = [(key, data['last_access'], data['size']) for key, data in self.memory_cache.items()]
        items.sort(key=lambda x: x[1])
        
        # Remove items until we're under limits
        for key, _, size in items:
            if len(self.memory_cache) <= self.max_memory_items * 0.8 and self.stats['memory_size'] <= self.max_memory_size * 0.8:
                break
            
            del self.memory_cache[key]
            self.stats['memory_size'] -= size
        
        logger.info(f"Memory cache cleaned up. Items: {len(self.memory_cache)}, Size: {self.stats['memory_size']}")
    
    async def get(self, prefix: str, key_data: Any) -> Optional[Any]:
        """Get cached value with multi-layer lookup"""
        cache_key = self._generate_cache_key(prefix, key_data)
        current_time = time.time()
        
        # L1: Check memory cache
        if cache_key in self.memory_cache:
            entry = self.memory_cache[cache_key]
            if current_time - entry['timestamp'] < self.ttl:
                entry['last_access'] = current_time
                self.stats['memory_hits'] += 1
                logger.debug(f"Memory cache hit: {cache_key}")
                return entry['data']
            else:
                # Expired, remove from memory
                self.stats['memory_size'] -= entry['size']
                del self.memory_cache[cache_key]
        
        # L2: Check disk cache
        try:
            disk_entry = self.disk_cache.get(cache_key)
            if disk_entry and current_time - disk_entry['timestamp'] < self.ttl:
                # Move to memory cache for faster future access
                data = disk_entry['data']
                size = self._estimate_memory_size(data)
                
                self.memory_cache[cache_key] = {
                    'data': data,
                    'timestamp': disk_entry['timestamp'],
                    'last_access': current_time,
                    'size': size
                }
                self.stats['memory_size'] += size
                self.stats['disk_hits'] += 1
                
                logger.debug(f"Disk cache hit: {cache_key}")
                self._cleanup_memory_cache()
                return data
            elif disk_entry:
                # Expired, remove from disk
                del self.disk_cache[cache_key]
        except Exception as e:
            logger.error(f"Disk cache error: {e}")
        
        # Cache miss
        self.stats['misses'] += 1
        logger.debug(f"Cache miss: {cache_key}")
        return None
    
    async def set(self, prefix: str, key_data: Any, value: Any) -> bool:
        """Set cached value in both layers"""
        cache_key = self._generate_cache_key(prefix, key_data)
        current_time = time.time()
        size = self._estimate_memory_size(value)
        
        try:
            # Store in memory cache
            self.memory_cache[cache_key] = {
                'data': value,
                'timestamp': current_time,
                'last_access': current_time,
                'size': size
            }
            self.stats['memory_size'] += size
            
            # Store in disk cache for persistence
            disk_entry = {
                'data': value,
                'timestamp': current_time
            }
            self.disk_cache.set(cache_key, disk_entry, expire=int(self.ttl))
            
            # Cleanup if needed
            self._cleanup_memory_cache()
            
            logger.debug(f"Cached: {cache_key}")
            return True
            
        except Exception as e:
            logger.error(f"Cache set error: {e}")
            return False
    
    async def get_document(self, url: str) -> Optional[Dict]:
        """Get cached processed document"""
        return await self.get("document", url)
    
    async def set_document(self, url: str, document_data: Dict) -> bool:
        """Cache processed document"""
        return await self.set("document", url, document_data)
    
    async def get_answer(self, question: str, doc_hash: str) -> Optional[str]:
        """Get cached answer"""
        key_data = {"question": question, "doc_hash": doc_hash}
        return await self.get("answer", key_data)
    
    async def set_answer(self, question: str, doc_hash: str, answer: str) -> bool:
        """Cache answer"""
        key_data = {"question": question, "doc_hash": doc_hash}
        return await self.set("answer", key_data, answer)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        total_requests = self.stats['memory_hits'] + self.stats['disk_hits'] + self.stats['misses']
        
        if total_requests > 0:
            hit_rate = (self.stats['memory_hits'] + self.stats['disk_hits']) / total_requests * 100
            memory_hit_rate = self.stats['memory_hits'] / total_requests * 100
            disk_hit_rate = self.stats['disk_hits'] / total_requests * 100
        else:
            hit_rate = memory_hit_rate = disk_hit_rate = 0
        
        return {
            'total_requests': total_requests,
            'hit_rate': round(hit_rate, 2),
            'memory_hit_rate': round(memory_hit_rate, 2),
            'disk_hit_rate': round(disk_hit_rate, 2),
            'memory_items': len(self.memory_cache),
            'memory_size_mb': round(self.stats['memory_size'] / 1024 / 1024, 2),
            'disk_items': len(self.disk_cache),
            'disk_size_mb': round(self.disk_cache.volume() / 1024 / 1024, 2) if hasattr(self.disk_cache, 'volume') else 0
        }
    
    async def clear_expired(self):
        """Clear expired entries from both caches"""
        current_time = time.time()
        expired_memory = []
        
        # Clean memory cache
        for key, entry in self.memory_cache.items():
            if current_time - entry['timestamp'] > self.ttl:
                expired_memory.append(key)
        
        for key in expired_memory:
            entry = self.memory_cache.pop(key)
            self.stats['memory_size'] -= entry['size']
        
        # Clean disk cache
        try:
            self.disk_cache.expire()
        except Exception as e:
            logger.error(f"Disk cache expire error: {e}")
        
        if expired_memory:
            logger.info(f"Cleared {len(expired_memory)} expired entries from memory cache")
    
    async def close(self):
        """Clean up resources"""
        try:
            self.disk_cache.close()
        except Exception as e:
            logger.error(f"Error closing disk cache: {e}")
