"""Real-Time Ingestion Progress Tracker progress

Provides visual progress tracking during document ingestion with:
- Per-file progress display
- File size information
- Chunk counts and timing
- Summary statistics

Feature: INGESTION_PROGRESS
Introduced: progress
Lifecycle: ACTIVE
"""

import os
import time
import sys

# ANSI Colors (bold for DietPi compatibility)
RED = '\033[1;31m'
GREEN = '\033[1;32m'
YELLOW = '\033[1;33m'
CYAN = '\033[1;36m'
BLUE = '\033[1;34m'
NC = '\033[0m'


def format_size(bytes_count):
    """Format file size human-readable"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_count < 1024:
            return f"{bytes_count:.1f}{unit}"
        bytes_count /= 1024
    return f"{bytes_count:.1f}TB"


def format_duration(seconds):
    """Format duration human-readable"""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins}m{secs}s"
    else:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        return f"{hours}h{mins}m"


class IngestionProgressTracker:
    """Real-time ingestion progress tracking"""
    
    def __init__(self, total_files):
        self.total_files = total_files
        self.current_file = 0
        self.global_start = time.time()
        self.total_chunks = 0
        self.total_chars = 0
        self.success_count = 0
        self.failed_count = 0
        self.skipped_count = 0
        self.file_results = []
    
    def start_file(self, filepath):
        """Start processing a file"""
        self.current_file += 1
        self.current_filepath = filepath
        self.file_start = time.time()
        self.file_chunks = 0
        
        filename = os.path.basename(filepath)
        filesize = os.path.getsize(filepath) if os.path.exists(filepath) else 0
        sizestr = format_size(filesize)
        
        # Print progress line
        print(f"{CYAN}[{self.current_file}/{self.total_files}]{NC} {filename} {BLUE}({sizestr}){NC}", end="", flush=True)
    
    def update_chunk_progress(self, chunk_count):
        """Update during chunk processing"""
        if chunk_count % 10 == 0 and chunk_count > 0:
            print(f"\r{CYAN}[{self.current_file}/{self.total_files}]{NC} ... {YELLOW}{chunk_count} chunks{NC}", end="", flush=True)
    
    def finish_file(self, success, chunk_count=0, chars=0, error=None, reason=None, sparse=False):
        """Complete processing a file"""
        duration = time.time() - self.file_start
        
        if success:
            self.success_count += 1
            self.total_chunks += chunk_count
            self.total_chars += chars
            sparse_tag = " +sparse" if sparse else ""
            print(f" -> {GREEN}OK{NC} ({chunk_count} chunks, {chars} chars{sparse_tag}) [{duration:.1f}s]")
            self.file_results.append({
                "status": "success",
                "chunks": chunk_count,
                "chars": chars,
                "duration": duration,
            })
        elif reason:
            # Skipped
            self.skipped_count += 1
            print(f" -> {YELLOW}SKIP{NC} ({reason})")
            self.file_results.append({"status": "skipped", "reason": reason})
        else:
            # Error
            self.failed_count += 1
            error_msg = str(error)[:50] if error else "Unknown error"
            print(f" -> {RED}ERROR{NC}: {error_msg}")
            self.file_results.append({"status": "error", "error": error_msg})
    
    def print_summary(self):
        """Print final summary"""
        total_time = time.time() - self.global_start
        
        print("")
        print(f"{GREEN}═══════════════════════════════════════{NC}")
        print(f"{GREEN}  Ingestion Complete!{NC}")
        print(f"{GREEN}═══════════════════════════════════════{NC}")
        print("")
        print(f"{CYAN}Summary:{NC}")
        print(f"  {GREEN}✓ Success:{NC} {self.success_count} files")
        print(f"  {YELLOW}○ Skipped:{NC} {self.skipped_count} files")
        print(f"  {RED}✗ Failed:{NC} {self.failed_count} files")
        print(f"  {BLUE}📦 Chunks:{NC} {self.total_chunks} total")
        print(f"  {BLUE}📝 Chars:{NC} {self.total_chars:,}")
        print(f"  {BLUE}⏱ Duration:{NC} {format_duration(total_time)}")
        
        if self.success_count > 0:
            avg_time = total_time / self.success_count
            avg_chunks = self.total_chunks / self.success_count
            print(f"  {BLUE}⚡ Speed:{NC} {avg_time:.1f}s/file, {avg_chunks:.0f} chunks/file")
        
        return {
            "success": self.success_count,
            "skipped": self.skipped_count,
            "errors": self.failed_count,
            "total_chunks": self.total_chunks,
            "total_chars": self.total_chars,
            "duration": total_time,
            "files": self.file_results,
        }


def create_tracker(total_files):
    """Factory function to create a tracker"""
    return IngestionProgressTracker(total_files)
