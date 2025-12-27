"""
Batch Processor - Efficient batch processing for synthesis.

Provides:
1. Parallel processing of multiple synthesis requests
2. Queue-based async processing
3. Progress tracking and callbacks
"""

import asyncio
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from loguru import logger

from .synthesizer import BanglaSynthesizer


@dataclass
class SynthesisRequest:
    """Individual synthesis request."""
    request_id: str
    text: str
    voice_id: str | None = None
    speaker_embedding: np.ndarray | None = None
    output_path: Path | None = None
    priority: int = 0  # Higher = more priority
    callback: Callable | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class SynthesisResult:
    """Result of a synthesis request."""
    request_id: str
    audio: np.ndarray | None
    sample_rate: int
    success: bool
    error: str | None = None
    duration_ms: float = 0
    metadata: dict = field(default_factory=dict)


class BatchProcessor:
    """
    Batch processor for efficient synthesis.
    
    Handles multiple synthesis requests efficiently using:
    - Request batching for GPU efficiency
    - Priority queuing
    - Parallel I/O operations
    
    Example:
        >>> processor = BatchProcessor()
        >>> 
        >>> # Create requests
        >>> requests = [
        ...     SynthesisRequest(
        ...         request_id=f"req_{i}",
        ...         text=f"বাক্য {i}",
        ...         voice_id="voice_123"
        ...     )
        ...     for i in range(10)
        ... ]
        >>> 
        >>> # Process batch
        >>> results = processor.process_batch(requests)
    """

    def __init__(
        self,
        synthesizer: BanglaSynthesizer | None = None,
        max_workers: int = 4,
        device: str | None = None
    ):
        """
        Initialize batch processor.
        
        Args:
            synthesizer: Synthesizer instance (created if not provided)
            max_workers: Number of parallel workers for I/O
            device: Device for synthesis
        """
        self.synthesizer = synthesizer or BanglaSynthesizer(device=device)
        self.max_workers = max_workers
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        
        logger.info(f"BatchProcessor initialized with {max_workers} workers")

    def process_batch(
        self,
        requests: list[SynthesisRequest],
        progress_callback: Callable[[int, int], None] | None = None
    ) -> list[SynthesisResult]:
        """
        Process a batch of synthesis requests.
        
        Args:
            requests: List of synthesis requests
            progress_callback: Called with (completed, total) after each request
            
        Returns:
            List of synthesis results
        """
        if not requests:
            return []
        
        logger.info(f"Processing batch of {len(requests)} requests")
        
        # Sort by priority (higher first)
        sorted_requests = sorted(requests, key=lambda r: -r.priority)
        
        results = []
        for i, request in enumerate(sorted_requests):
            try:
                result = self._process_single(request)
                results.append(result)
                
                # Call progress callback
                if progress_callback:
                    progress_callback(i + 1, len(requests))
                
                # Execute callback if provided
                if request.callback:
                    try:
                        request.callback(result)
                    except Exception as e:
                        logger.warning(f"Callback error: {e}")
                        
            except Exception as e:
                logger.error(f"Request {request.request_id} failed: {e}")
                results.append(SynthesisResult(
                    request_id=request.request_id,
                    audio=None,
                    sample_rate=24000,
                    success=False,
                    error=str(e)
                ))
        
        logger.info(f"Batch complete: {sum(1 for r in results if r.success)}/{len(results)} successful")
        return results

    def _process_single(self, request: SynthesisRequest) -> SynthesisResult:
        """Process a single synthesis request."""
        start_time = time.time()
        
        try:
            # Synthesize
            audio = self.synthesizer.synthesize(
                text=request.text,
                voice_id=request.voice_id,
                speaker_embedding=request.speaker_embedding
            )
            
            duration_ms = (time.time() - start_time) * 1000
            
            # Save if output path provided
            if request.output_path:
                self._save_audio_async(audio, request.output_path)
            
            return SynthesisResult(
                request_id=request.request_id,
                audio=audio,
                sample_rate=24000,
                success=True,
                duration_ms=duration_ms,
                metadata=request.metadata
            )
            
        except Exception as e:
            return SynthesisResult(
                request_id=request.request_id,
                audio=None,
                sample_rate=24000,
                success=False,
                error=str(e),
                duration_ms=(time.time() - start_time) * 1000
            )

    def _save_audio_async(self, audio: np.ndarray, path: Path) -> None:
        """Save audio asynchronously."""
        def save():
            import soundfile as sf
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(path), audio, 24000)
        
        self.executor.submit(save)

    def shutdown(self) -> None:
        """Shutdown the processor."""
        self.executor.shutdown(wait=True)


class AsyncBatchProcessor:
    """
    Async batch processor for high-throughput scenarios.
    
    Uses asyncio for non-blocking request handling.
    """

    def __init__(
        self,
        synthesizer: BanglaSynthesizer | None = None,
        max_concurrent: int = 4,
        device: str | None = None
    ):
        """Initialize async processor."""
        self.synthesizer = synthesizer or BanglaSynthesizer(device=device)
        self.max_concurrent = max_concurrent
        self.semaphore = asyncio.Semaphore(max_concurrent)

    async def process_batch(
        self,
        requests: list[SynthesisRequest],
        progress_callback: Callable[[int, int], None] | None = None
    ) -> list[SynthesisResult]:
        """
        Process batch asynchronously.
        
        Args:
            requests: Synthesis requests
            progress_callback: Progress callback
            
        Returns:
            Results in same order as requests
        """
        if not requests:
            return []
        
        completed = 0
        
        async def process_with_semaphore(request: SynthesisRequest) -> SynthesisResult:
            nonlocal completed
            async with self.semaphore:
                result = await asyncio.get_event_loop().run_in_executor(
                    None,
                    self._process_sync,
                    request
                )
                completed += 1
                if progress_callback:
                    progress_callback(completed, len(requests))
                return result
        
        tasks = [process_with_semaphore(req) for req in requests]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Convert exceptions to error results
        final_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                final_results.append(SynthesisResult(
                    request_id=requests[i].request_id,
                    audio=None,
                    sample_rate=24000,
                    success=False,
                    error=str(result)
                ))
            else:
                final_results.append(result)
        
        return final_results

    def _process_sync(self, request: SynthesisRequest) -> SynthesisResult:
        """Synchronous processing for executor."""
        start_time = time.time()
        
        try:
            audio = self.synthesizer.synthesize(
                text=request.text,
                voice_id=request.voice_id,
                speaker_embedding=request.speaker_embedding
            )
            
            return SynthesisResult(
                request_id=request.request_id,
                audio=audio,
                sample_rate=24000,
                success=True,
                duration_ms=(time.time() - start_time) * 1000,
                metadata=request.metadata
            )
        except Exception as e:
            return SynthesisResult(
                request_id=request.request_id,
                audio=None,
                sample_rate=24000,
                success=False,
                error=str(e),
                duration_ms=(time.time() - start_time) * 1000
            )


class SynthesisQueue:
    """
    Queue-based synthesis for continuous processing.
    
    Ideal for web APIs where requests come in continuously.
    """

    def __init__(
        self,
        synthesizer: BanglaSynthesizer | None = None,
        num_workers: int = 2,
        device: str | None = None
    ):
        """
        Initialize synthesis queue.
        
        Args:
            synthesizer: Synthesizer instance
            num_workers: Number of worker threads
            device: Device for synthesis
        """
        self.synthesizer = synthesizer or BanglaSynthesizer(device=device)
        self.num_workers = num_workers
        
        self.request_queue: queue.PriorityQueue = queue.PriorityQueue()
        self.result_store: dict[str, SynthesisResult] = {}
        self.result_events: dict[str, threading.Event] = {}
        
        self._workers: list[threading.Thread] = []
        self._running = False
        self._lock = threading.Lock()

    def start(self) -> None:
        """Start the queue workers."""
        if self._running:
            return
        
        self._running = True
        
        for i in range(self.num_workers):
            worker = threading.Thread(
                target=self._worker_loop,
                name=f"synthesis-worker-{i}",
                daemon=True
            )
            worker.start()
            self._workers.append(worker)
        
        logger.info(f"SynthesisQueue started with {self.num_workers} workers")

    def stop(self) -> None:
        """Stop the queue workers."""
        self._running = False
        
        # Add poison pills
        for _ in self._workers:
            self.request_queue.put((0, None))
        
        for worker in self._workers:
            worker.join(timeout=5)
        
        self._workers.clear()
        logger.info("SynthesisQueue stopped")

    def submit(self, request: SynthesisRequest) -> str:
        """
        Submit a request to the queue.
        
        Args:
            request: Synthesis request
            
        Returns:
            Request ID for tracking
        """
        with self._lock:
            event = threading.Event()
            self.result_events[request.request_id] = event
        
        # Priority queue uses lowest first, so negate priority
        self.request_queue.put((-request.priority, request))
        
        return request.request_id

    def get_result(
        self,
        request_id: str,
        timeout: float | None = None
    ) -> SynthesisResult | None:
        """
        Get the result of a request.
        
        Args:
            request_id: Request ID
            timeout: Maximum time to wait
            
        Returns:
            Result if available, None if timeout
        """
        event = self.result_events.get(request_id)
        if event is None:
            return None
        
        # Wait for completion
        if not event.wait(timeout=timeout):
            return None
        
        return self.result_store.get(request_id)

    def _worker_loop(self) -> None:
        """Worker loop for processing requests."""
        while self._running:
            try:
                # Get next request
                priority, request = self.request_queue.get(timeout=1)
                
                if request is None:  # Poison pill
                    break
                
                # Process request
                start_time = time.time()
                
                try:
                    audio = self.synthesizer.synthesize(
                        text=request.text,
                        voice_id=request.voice_id,
                        speaker_embedding=request.speaker_embedding
                    )
                    
                    result = SynthesisResult(
                        request_id=request.request_id,
                        audio=audio,
                        sample_rate=24000,
                        success=True,
                        duration_ms=(time.time() - start_time) * 1000,
                        metadata=request.metadata
                    )
                except Exception as e:
                    result = SynthesisResult(
                        request_id=request.request_id,
                        audio=None,
                        sample_rate=24000,
                        success=False,
                        error=str(e),
                        duration_ms=(time.time() - start_time) * 1000
                    )
                
                # Store result and signal completion
                with self._lock:
                    self.result_store[request.request_id] = result
                    event = self.result_events.get(request.request_id)
                    if event:
                        event.set()
                
                # Call callback if provided
                if request.callback:
                    try:
                        request.callback(result)
                    except Exception as e:
                        logger.warning(f"Callback error: {e}")
                
            except queue.Empty:
                continue


class StreamingBatchProcessor:
    """
    Streaming processor for long-form content.
    
    Processes text in chunks and yields audio progressively.
    """

    def __init__(
        self,
        synthesizer: BanglaSynthesizer | None = None,
        device: str | None = None
    ):
        """Initialize streaming processor."""
        self.synthesizer = synthesizer or BanglaSynthesizer(device=device)

    def process_streaming(
        self,
        text: str,
        voice_id: str | None = None,
        speaker_embedding: np.ndarray | None = None,
        chunk_callback: Callable[[np.ndarray, int], None] | None = None
    ):
        """
        Process text with streaming output.
        
        Args:
            text: Full text to synthesize
            voice_id: Voice ID
            speaker_embedding: Speaker embedding
            chunk_callback: Called with (audio_chunk, chunk_index) for each chunk
            
        Yields:
            Audio chunks as they are generated
        """
        for i, audio_chunk in enumerate(
            self.synthesizer.synthesize_streaming(
                text=text,
                voice_id=voice_id,
                speaker_embedding=speaker_embedding
            )
        ):
            if chunk_callback:
                chunk_callback(audio_chunk, i)
            yield audio_chunk


def create_batch_processor(
    mode: str = "sync",
    device: str | None = None,
    **kwargs
) -> BatchProcessor | AsyncBatchProcessor | SynthesisQueue:
    """
    Factory function to create appropriate batch processor.
    
    Args:
        mode: Processing mode ("sync", "async", "queue")
        device: Device for synthesis
        **kwargs: Additional arguments for processor
        
    Returns:
        Batch processor instance
    """
    if mode == "sync":
        return BatchProcessor(device=device, **kwargs)
    elif mode == "async":
        return AsyncBatchProcessor(device=device, **kwargs)
    elif mode == "queue":
        processor = SynthesisQueue(device=device, **kwargs)
        processor.start()
        return processor
    else:
        raise ValueError(f"Unknown mode: {mode}")
