from typing import List, Tuple, Optional
import time
import logging
import tempfile
import os
import requests

from app.models.rag_models import FileChunk

logger = logging.getLogger(__name__)

try:
    # Docling is an optional dependency that performs document understanding.
    # It can take a local path or a URL as input. We use it here with file URLs.
    from docling.document_converter import DocumentConverter  # type: ignore
except ImportError:  # pragma: no cover
    DocumentConverter = None  # type: ignore

try:
    # pikepdf for PDF normalization (fixes malformed PDFs)
    import pikepdf  # type: ignore
    _HAS_PIKEPDF = True
except ImportError:
    _HAS_PIKEPDF = False
    pikepdf = None  # type: ignore

try:
    # pypdf for quick PDF validation (check page dimensions)
    from pypdf import PdfReader  # type: ignore
    _HAS_PYPDF = True
except ImportError:
    _HAS_PYPDF = False
    PdfReader = None  # type: ignore


class DoclingFileProcessor:
    """
    Small adapter around Docling that turns a document (referenced by URL)
    into our internal `FileChunk` objects.

    Design goals:
    - Keep Docling-specific logic isolated from the rest of the RAG stack.
    - Produce `FileChunk` instances so `FileRagService.ingest_file` can be reused.
    - Use a simple, robust chunking strategy based on markdown output.
    - Normalize problematic PDFs before processing to improve compatibility.
    """

    def __init__(self) -> None:
        if DocumentConverter is None:
            raise ImportError(
                "Docling is not installed. Please add `docling` to requirements.txt "
                "and install dependencies."
            )
        self._converter = DocumentConverter()
        
        if _HAS_PIKEPDF:
            logger.info("DoclingFileProcessor: pikepdf available for PDF normalization")
        else:
            logger.warning("DoclingFileProcessor: pikepdf not available, PDF normalization disabled")
        
        if _HAS_PYPDF:
            logger.info("DoclingFileProcessor: pypdf available for PDF validation")
        else:
            logger.warning("DoclingFileProcessor: pypdf not available, will normalize all PDFs")

    def _pdf_needs_normalization(self, pdf_path: str) -> bool:
        """
        Quick check if a PDF has valid page dimensions using pypdf.
        
        This is much faster than normalizing all PDFs - takes milliseconds
        vs. 10-30 seconds for full normalization.
        
        Returns True if normalization is needed, False if PDF is clean.
        """
        if not _HAS_PYPDF:
            # Can't check, assume normalization is needed
            return True
        
        try:
            check_start = time.time()
            reader = PdfReader(pdf_path)
            
            # Check first few pages for valid mediabox (page dimensions)
            pages_to_check = min(3, len(reader.pages))
            for i in range(pages_to_check):
                page = reader.pages[i]
                mediabox = page.mediabox
                
                # Verify mediabox has valid dimensions
                if mediabox is None:
                    logger.info(f"[TIMER] PDF validation: Page {i} has no mediabox - needs normalization")
                    return True
                
                width = float(mediabox.width)
                height = float(mediabox.height)
                
                if width <= 0 or height <= 0:
                    logger.info(f"[TIMER] PDF validation: Page {i} has invalid dimensions ({width}x{height}) - needs normalization")
                    return True
            
            check_duration = time.time() - check_start
            logger.info(f"[TIMER] PDF validation passed in {check_duration:.3f}s - no normalization needed")
            return False
            
        except Exception as e:
            logger.warning(f"[TIMER] PDF validation failed: {e} - will normalize")
            return True

    def _download_file(self, url: str, dest_path: str) -> None:
        """Download a file from URL to local path."""
        logger.info(f"[TIMER] Downloading file from {url[:80]}...")
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()
        
        with open(dest_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        file_size = os.path.getsize(dest_path)
        logger.info(f"[TIMER] Downloaded {file_size / 1024 / 1024:.2f} MB")

    def _normalize_pdf(self, input_path: str, output_path: str) -> bool:
        """
        Normalize a PDF using pikepdf to fix common issues:
        - Missing page dimensions
        - Corrupted metadata
        - Non-standard PDF structures
        
        Returns True if normalization was successful, False otherwise.
        """
        if not _HAS_PIKEPDF:
            logger.warning("pikepdf not available, skipping PDF normalization")
            return False
            
        try:
            logger.info(f"[TIMER] Normalizing PDF with pikepdf...")
            normalize_start = time.time()
            
            # Open the PDF and re-save it (this fixes many structural issues)
            with pikepdf.open(input_path, allow_overwriting_input=False) as pdf:
                # Remove any problematic metadata that might cause issues
                # Save with linearization for better streaming/random access
                pdf.save(
                    output_path,
                    linearize=True,  # Optimize for web viewing
                    compress_streams=True,  # Compress content streams
                )
            
            normalize_duration = time.time() - normalize_start
            output_size = os.path.getsize(output_path) / 1024 / 1024
            logger.info(f"[TIMER] PDF normalized in {normalize_duration:.2f}s (output: {output_size:.2f} MB)")
            return True
            
        except Exception as e:
            logger.warning(f"PDF normalization failed: {e}. Will try original file.")
            return False

    def process_file_from_url(self, file_url: str, file_name: str) -> Tuple[List[FileChunk], dict]:
        """
        Fetch and parse a document from a URL using Docling, then chunk it.

        For PDFs, we first normalize the file using pikepdf to fix common issues
        (missing page dimensions, corrupted metadata, etc.) before processing.

        For now we:
        - Download the file locally (for PDFs that need normalization)
        - Normalize PDF if needed using pikepdf
        - Parse the document via Docling
        - Export to markdown
        - Chunk by paragraphs with a simple max-length heuristic.

        This keeps the interface stable while allowing you to iterate on
        chunking logic later (e.g., respect headings, pages, tables, etc.).
        
        Returns:
            Tuple of (chunks, timing_info) where timing_info contains stage durations
        """
        timing = {}
        is_pdf = file_name.lower().endswith('.pdf')
        temp_dir = None
        source_for_docling = file_url  # Default: let Docling download directly
        
        try:
            # Stage 0: For PDFs, always download and normalize
            # (pypdf validation doesn't catch all Docling-incompatible PDFs)
            if is_pdf and _HAS_PIKEPDF:
                logger.info(f"[TIMER] {file_name}: PDF detected, downloading and normalizing...")
                temp_dir = tempfile.mkdtemp(prefix="docling_")
                
                # Download
                download_start = time.time()
                original_path = os.path.join(temp_dir, "original.pdf")
                self._download_file(file_url, original_path)
                download_duration = time.time() - download_start
                timing["download_seconds"] = round(download_duration, 2)
                
                # Always normalize PDFs for maximum Docling compatibility
                normalize_start = time.time()
                normalized_path = os.path.join(temp_dir, "normalized.pdf")
                
                if self._normalize_pdf(original_path, normalized_path):
                    source_for_docling = normalized_path
                    timing["normalized"] = True
                    logger.info(f"[TIMER] {file_name}: Using normalized PDF for Docling")
                else:
                    source_for_docling = original_path
                    timing["normalized"] = False
                    logger.info(f"[TIMER] {file_name}: Normalization failed, using original PDF")
                
                normalize_duration = time.time() - normalize_start
                timing["normalize_seconds"] = round(normalize_duration, 2)
            
            # Stage 1: Parse with Docling
            logger.info(f"[TIMER] {file_name}: Starting Docling parse stage...")
            parse_start = time.time()
            
            # Convert the document
            result = self._converter.convert(source_for_docling)
            doc = result.document
            
            parse_duration = time.time() - parse_start
            timing["parse_seconds"] = round(parse_duration, 2)
            logger.info(f"[TIMER] {file_name}: Docling parse completed in {parse_duration:.2f}s")

            # Stage 2: Export to markdown
            logger.info(f"[TIMER] {file_name}: Starting markdown export stage...")
            export_start = time.time()
            
            # Use markdown as a generic, layout-preserving representation.
            markdown_text: str = doc.export_to_markdown()
            
            export_duration = time.time() - export_start
            timing["markdown_export_seconds"] = round(export_duration, 2)
            logger.info(f"[TIMER] {file_name}: Markdown export completed in {export_duration:.2f}s (length: {len(markdown_text)} chars)")

            # Simple paragraph-based chunking with a character limit.
            max_chars_per_chunk = 1200
            paragraphs = [p.strip() for p in markdown_text.split("\n\n") if p.strip()]

            chunks: List[FileChunk] = []
            buffer: List[str] = []
            buffer_len = 0
            chunk_index = 0

            def flush_buffer() -> None:
                nonlocal buffer, buffer_len, chunk_index
                if not buffer:
                    return
                content = "\n\n".join(buffer).strip()
                if not content:
                    buffer = []
                    buffer_len = 0
                    return
                chunks.append(
                    FileChunk(
                        content=content,
                        chunk_index=chunk_index,
                    )
                )
                chunk_index += 1
                buffer = []
                buffer_len = 0

            for para in paragraphs:
                para_len = len(para)

                # If a single paragraph is longer than max_chars_per_chunk,
                # hard-split it into fixed-size windows.
                if para_len > max_chars_per_chunk:
                    flush_buffer()
                    start = 0
                    while start < para_len:
                        window = para[start : start + max_chars_per_chunk]
                        chunks.append(
                            FileChunk(
                                content=window.strip(),
                                chunk_index=chunk_index,
                            )
                        )
                        chunk_index += 1
                        start += max_chars_per_chunk
                    continue

                # If adding this paragraph would overflow the buffer, flush first.
                if buffer_len + para_len + (2 if buffer else 0) > max_chars_per_chunk:
                    flush_buffer()

                buffer.append(para)
                buffer_len += para_len + (2 if buffer_len > 0 else 0)

            # Flush any remaining text.
            flush_buffer()
            
            # Stage 3: Chunking complete
            timing["chunks_created"] = len(chunks)
            timing["markdown_length"] = len(markdown_text)
            
            # Calculate total time
            total_time = timing.get("download_seconds", 0) + timing.get("normalize_seconds", 0) + \
                         timing.get("parse_seconds", 0) + timing.get("markdown_export_seconds", 0)
            timing["total_docling_seconds"] = round(total_time, 2)
            
            logger.info(
                f"[TIMER] {file_name}: Processing completed - {len(chunks)} chunks created. "
                f"Total Docling time: {timing['total_docling_seconds']:.2f}s"
            )

            return chunks, timing
            
        finally:
            # Clean up temp directory
            if temp_dir and os.path.exists(temp_dir):
                try:
                    import shutil
                    shutil.rmtree(temp_dir)
                    logger.debug(f"Cleaned up temp directory: {temp_dir}")
                except Exception as e:
                    logger.warning(f"Failed to clean up temp directory {temp_dir}: {e}")

