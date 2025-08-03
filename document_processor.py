import asyncio
import aiohttp
import fitz  # PyMuPDF
import docx
import mammoth
import spacy
import re
import time
from typing import List, Dict, Optional, Tuple
from io import BytesIO
import hashlib
from loguru import logger
import ftfy
from models import ProcessedDocument, DocumentSection, DocumentMetadata
from config import settings

class AdvancedDocumentProcessor:
    def __init__(self):
        self.session: Optional[aiohttp.ClientSession] = None
        self.nlp = None
        self._init_nlp()
        
    def _init_nlp(self):
        """Initialize spaCy model for advanced text processing"""
        try:
            self.nlp = spacy.load(settings.SPACY_MODEL)
            # Disable unnecessary components for speed
            self.nlp.disable_pipes(["tagger", "parser", "ner", "lemmatizer"])
            
            # Add sentencizer for sentence boundary detection (FIX for the SpaCy error)
            if 'sentencizer' not in self.nlp.pipe_names:
                self.nlp.add_pipe('sentencizer')
            
            logger.info("✓ SpaCy model loaded successfully with sentencizer")
        except Exception as e:
            logger.warning(f"SpaCy not available: {e}")
            self.nlp = None
    
    async def get_session(self) -> aiohttp.ClientSession:
        """Get or create async HTTP session"""
        if self.session is None:
            connector = aiohttp.TCPConnector(
                limit=50,
                limit_per_host=20,
                keepalive_timeout=60,
                enable_cleanup_closed=True
            )
            timeout = aiohttp.ClientTimeout(total=120, connect=30)
            self.session = aiohttp.ClientSession(
                connector=connector,
                timeout=timeout,
                headers={'User-Agent': 'HackRx-DocumentProcessor/1.0'}
            )
        return self.session

    async def download_document(self, url: str) -> bytes:
        """Download document with retry logic and better error handling"""
        session = await self.get_session()
        
        for attempt in range(3):
            try:
                logger.info(f"📥 Downloading document (attempt {attempt + 1})")
                async with session.get(url) as response:
                    if response.status == 200:
                        content = await response.read()
                        
                        # Check file size
                        if len(content) > settings.MAX_FILE_SIZE:
                            raise Exception(f"File too large: {len(content)} bytes")
                        
                        logger.info(f"✓ Downloaded {len(content)} bytes")
                        return content
                    else:
                        raise aiohttp.ClientError(f"HTTP {response.status}")
                        
            except Exception as e:
                if attempt == 2:
                    raise Exception(f"Failed to download after 3 attempts: {e}")
                await asyncio.sleep(2 ** attempt)  # Exponential backoff

    def extract_pdf_advanced(self, pdf_content: bytes) -> Tuple[str, Dict]:
        """Advanced PDF extraction with metadata and structure preservation"""
        try:
            pdf_doc = fitz.open(stream=pdf_content, filetype="pdf")
            
            text_parts = []
            metadata = {
                'page_count': len(pdf_doc),
                'title': pdf_doc.metadata.get('title', ''),
                'subject': pdf_doc.metadata.get('subject', ''),
                'pages': []
            }
            
            for page_num in range(len(pdf_doc)):
                page = pdf_doc.load_page(page_num)
                
                # Extract text with layout preservation
                text = page.get_text("text")
                
                if text.strip():
                    # Clean and normalize text
                    text = self._clean_text_advanced(text)
                    text_parts.append(text)
                    
                    metadata['pages'].append({
                        'page_num': page_num + 1,
                        'char_count': len(text),
                        'word_count': len(text.split())
                    })
            
            pdf_doc.close()
            full_text = "\n\n".join(text_parts)
            
            logger.info(f"✓ PDF extracted: {len(full_text)} chars, {metadata['page_count']} pages")
            return full_text, metadata
            
        except Exception as e:
            logger.error(f"❌ PDF extraction failed: {e}")
            raise Exception(f"PDF processing error: {e}")

    def extract_docx_advanced(self, docx_content: bytes) -> Tuple[str, Dict]:
        """Advanced DOCX extraction with better formatting"""
        try:
            # Try mammoth first (better formatting preservation)
            try:
                result = mammoth.extract_raw_text(BytesIO(docx_content))
                text = result.value
                metadata = {'extraction_method': 'mammoth', 'messages': str(result.messages)}
            except Exception as mammoth_error:
                logger.warning(f"Mammoth failed: {mammoth_error}, falling back to python-docx")
                # Fallback to python-docx
                doc = docx.Document(BytesIO(docx_content))
                paragraphs = []
                for para in doc.paragraphs:
                    if para.text.strip():
                        paragraphs.append(para.text.strip())
                text = "\n\n".join(paragraphs)
                metadata = {'extraction_method': 'python-docx', 'paragraph_count': len(paragraphs)}
            
            text = self._clean_text_advanced(text)
            logger.info(f"✓ DOCX extracted: {len(text)} chars")
            return text, metadata
            
        except Exception as e:
            logger.error(f"❌ DOCX extraction failed: {e}")
            raise Exception(f"DOCX processing error: {e}")

    def _clean_text_advanced(self, text: str) -> str:
        """Advanced text cleaning and normalization"""
        # Fix encoding issues
        text = ftfy.fix_text(text)
        
        # Normalize whitespace but preserve paragraph structure
        text = re.sub(r'[ \t]+', ' ', text)  # Multiple spaces/tabs to single space
        text = re.sub(r'\n[ \t]*\n', '\n\n', text)  # Clean paragraph breaks
        text = re.sub(r'\n{3,}', '\n\n', text)  # Max 2 consecutive newlines
        
        # Remove or normalize problematic characters
        text = re.sub(r'[^\w\s.,!?():\-–—%$/@;"\'\n]', '', text)
        
        # Fix common OCR errors
        text = re.sub(r'\b(\w)\s+(\w)\b', r'\1\2', text)  # Fix spaced letters
        text = re.sub(r'(\d)\s+([.,]\d)', r'\1\2', text)  # Fix numbers
        
        # Normalize quotes and dashes
        text = re.sub(r'[""„"]', '"', text)
        text = re.sub(r'[''`´]', "'", text)
        text = re.sub(r'[–—―]', '-', text)
        
        return text.strip()

    def create_intelligent_sections(self, text: str, metadata: Dict) -> List[Dict]:
        """Create intelligent document sections instead of simple chunking"""
        sections = []
        
        # Split by clear section indicators
        section_patterns = [
            r'\n(?=Chapter\s+\d+)',
            r'\n(?=Section\s+\d+)',
            r'\n(?=Article\s+\d+)',
            r'\n(?=CHAPTER\s+[IVX]+)',
            r'\n(?=\d+\.\s+[A-Z])',  # Numbered sections
            r'\n(?=[A-Z][A-Z\s]{10,})\n',  # ALL CAPS headers
        ]
        
        text_parts = [text]
        for pattern in section_patterns:
            new_parts = []
            for part in text_parts:
                new_parts.extend(re.split(pattern, part))
            text_parts = new_parts
        
        # Process each section
        for i, section_text in enumerate(text_parts):
            if len(section_text.strip()) < 100:  # Skip very short sections
                continue
            
            # Use spaCy for intelligent sentence segmentation if available
            sentences = []
            try:
                if self.nlp and len(section_text) < 1000000:  # Limit for spaCy
                    doc = self.nlp(section_text)
                    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
                else:
                    # Fallback sentence splitting
                    sentences = self._split_sentences_advanced(section_text)
            except Exception as spacy_error:
                logger.warning(f"SpaCy sentence splitting failed: {spacy_error}, using fallback")
                sentences = self._split_sentences_advanced(section_text)
            
            # Ensure we have at least one sentence
            if not sentences and section_text.strip():
                sentences = [section_text.strip()]
            
            sections.append({
                'section_id': i,
                'text': section_text.strip(),
                'sentence_count': len(sentences),
                'char_count': len(section_text),
                'word_count': len(section_text.split()),
                'first_sentence': sentences[0] if sentences else '',
                'keywords': self._extract_keywords(section_text)
            })
        
        logger.info(f"✓ Created {len(sections)} intelligent sections")
        return sections

    def _split_sentences_advanced(self, text: str) -> List[str]:
        """Advanced sentence splitting without spaCy"""
        # More sophisticated sentence boundary detection
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        
        # Handle edge cases
        cleaned_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 10:  # Filter very short sentences
                cleaned_sentences.append(sentence)
        
        return cleaned_sentences

    def _extract_keywords(self, text: str, max_keywords: int = 10) -> List[str]:
        """Extract important keywords from text section"""
        # Simple but effective keyword extraction
        words = re.findall(r'\b[A-Za-z]{3,}\b', text.lower())
        
        # Common stop words to filter
        stop_words = {
            'the', 'and', 'are', 'for', 'not', 'but', 'have', 'this', 'that',
            'with', 'you', 'can', 'will', 'from', 'they', 'been', 'said', 'each',
            'which', 'their', 'time', 'way', 'about', 'out', 'many', 'then',
            'them', 'these', 'may', 'use', 'her', 'than', 'now', 'him', 'his'
        }
        
        # Count word frequencies
        word_freq = {}
        for word in words:
            if word not in stop_words and len(word) > 3:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        # Return top keywords
        keywords = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, freq in keywords[:max_keywords]]

    async def process_document_complete(self, url: str) -> ProcessedDocument:
        """Complete document processing pipeline"""
        start_time = time.time()
        
        try:
            # Download document
            content = await self.download_document(url)
            
            # Determine file type and extract
            if url.lower().endswith('.pdf') or b'%PDF' in content[:50]:
                text, metadata = self.extract_pdf_advanced(content)
                doc_type = 'pdf'
            elif url.lower().endswith(('.docx', '.doc')) or b'PK' in content[:10]:
                text, metadata = self.extract_docx_advanced(content)
                doc_type = 'docx'
            else:
                raise Exception("Unsupported document type")
            
            # Create intelligent sections
            sections_data = self.create_intelligent_sections(text, metadata)
            sections = [DocumentSection(**section) for section in sections_data]
            
            # Generate document hash for caching
            doc_hash = hashlib.md5(content).hexdigest()
            
            processing_time = time.time() - start_time
            
            # Create metadata object - handle missing fields gracefully
            doc_metadata = DocumentMetadata(
                page_count=metadata.get('page_count'),
                title=metadata.get('title', ''),
                subject=metadata.get('subject', ''),
                extraction_method=metadata.get('extraction_method', 'unknown'),
                char_count=len(text),
                word_count=len(text.split()),
                processing_time=processing_time
            )
            
            result = ProcessedDocument(
                success=True,
                document_type=doc_type,
                full_text=text,
                sections=sections,
                metadata=doc_metadata,
                doc_hash=doc_hash,
                processing_time=processing_time,
                total_chars=len(text),
                total_words=len(text.split()),
                url=url
            )
            
            logger.info(f"🎉 Document processed successfully in {processing_time:.2f}s")
            return result
            
        except Exception as e:
            logger.error(f"❌ Document processing failed: {e}")
            return ProcessedDocument(
                success=False,
                error=str(e),
                url=url
            )

    async def close(self):
        """Clean up resources"""
        if self.session:
            await self.session.close()
            self.session = None
            logger.info("✓ HTTP session closed")
