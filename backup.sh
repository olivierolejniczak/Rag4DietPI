#!/bin/bash
# RAG System - Backup Utility
# Backs up: scripts, config, lib, cache, Qdrant data, tracking

set -e

log_ok() { echo "[OK] $1"; }
log_err() { echo "[ERROR] $1" >&2; }
log_info() { echo "[INFO] $1"; }

cd "$(dirname "$0")"
source ./config.env 2>/dev/null || true

# Configuration
BACKUP_DIR="${BACKUP_DIR:-/mnt/dietpi_userdata/rag-backups}"
QDRANT_DATA_DIR="${QDRANT_DATA_DIR:-/mnt/dietpi_userdata/qdrant}"
SEARXNG_DATA_DIR="${SEARXNG_DATA_DIR:-/mnt/dietpi_userdata/searxng}"
PROJECT_DIR="$(pwd)"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
BACKUP_NAME="rag-backup-${TIMESTAMP}"

# Parse arguments
FULL_BACKUP=false
DATA_ONLY=false
CONFIG_ONLY=false
COMPRESS=true

show_help() {
    echo "Usage: ./backup.sh [options]"
    echo ""
    echo "Options:"
    echo "  --full         Full backup (all components)"
    echo "  --data         Data only (Qdrant, cache, tracking)"
    echo "  --config       Config only (scripts, settings, lib)"
    echo "  --no-compress  Skip compression"
    echo "  --output DIR   Custom backup directory"
    echo "  --name NAME    Custom backup name"
    echo "  --list         List existing backups"
    echo "  --help         Show this help"
    echo ""
    echo "Default: Full backup with compression"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --full) FULL_BACKUP=true; shift ;;
        --data) DATA_ONLY=true; shift ;;
        --config) CONFIG_ONLY=true; shift ;;
        --no-compress) COMPRESS=false; shift ;;
        --output) BACKUP_DIR="$2"; shift 2 ;;
        --name) BACKUP_NAME="$2"; shift 2 ;;
        --list)
            echo "Existing backups in $BACKUP_DIR:"
            ls -lh "$BACKUP_DIR"/*.tar.gz 2>/dev/null || echo "  No backups found"
            exit 0 ;;
        --help|-h) show_help; exit 0 ;;
        *) shift ;;
    esac
done

# Default to full backup
if ! $DATA_ONLY && ! $CONFIG_ONLY; then
    FULL_BACKUP=true
fi

echo "============================================"
echo " RAG System - Backup"
echo "============================================"
echo ""
echo "Project:   $PROJECT_DIR"
echo "Output:    $BACKUP_DIR"
echo "Name:      $BACKUP_NAME"
echo "Compress:  $COMPRESS"
echo ""

# Create backup directory
mkdir -p "$BACKUP_DIR"
BACKUP_PATH="$BACKUP_DIR/$BACKUP_NAME"
mkdir -p "$BACKUP_PATH"

# ============================================================================
# Backup Config (scripts, settings, lib)
# ============================================================================
if $FULL_BACKUP || $CONFIG_ONLY; then
    log_info "Backing up configuration..."
    
    # Scripts
    mkdir -p "$BACKUP_PATH/scripts"
    cp -v *.sh "$BACKUP_PATH/scripts/" 2>/dev/null || true
    cp -v *.env "$BACKUP_PATH/scripts/" 2>/dev/null || true
    cp -v *.md "$BACKUP_PATH/scripts/" 2>/dev/null || true
    log_ok "Scripts backed up"
    
    # Python modules
    if [ -d "lib" ]; then
        cp -r lib "$BACKUP_PATH/"
        log_ok "Python modules backed up ($(ls lib/*.py 2>/dev/null | wc -l) files)"
    fi
fi

# ============================================================================
# Backup Data (Qdrant, cache, tracking)
# ============================================================================
if $FULL_BACKUP || $DATA_ONLY; then
    log_info "Backing up data..."
    
    # Cache
    if [ -d "cache" ]; then
        cp -r cache "$BACKUP_PATH/"
        CACHE_SIZE=$(du -sh cache 2>/dev/null | cut -f1)
        log_ok "Cache backed up ($CACHE_SIZE)"
    fi
    
    # Tracking
    if [ -d ".ingest_tracking" ]; then
        cp -r .ingest_tracking "$BACKUP_PATH/"
        TRACK_COUNT=$(ls .ingest_tracking/*.json 2>/dev/null | wc -l)
        log_ok "Tracking data backed up ($TRACK_COUNT files)"
    fi
    
    # Qdrant data (stop container for consistency)
    if [ -d "$QDRANT_DATA_DIR" ]; then
        log_info "Backing up Qdrant data..."
        
        # Check if Qdrant is running
        QDRANT_RUNNING=false
        if docker ps --format '{{.Names}}' | grep -q "^qdrant$"; then
            QDRANT_RUNNING=true
            log_info "Stopping Qdrant for consistent backup..."
            docker stop qdrant
            # Ensure Qdrant is restarted even if the backup fails midway.
            trap 'docker start qdrant >/dev/null 2>&1 || true' EXIT
            sleep 2
        fi
        
        mkdir -p "$BACKUP_PATH/qdrant"
        cp -r "$QDRANT_DATA_DIR"/* "$BACKUP_PATH/qdrant/" 2>/dev/null || true
        QDRANT_SIZE=$(du -sh "$QDRANT_DATA_DIR" 2>/dev/null | cut -f1)
        log_ok "Qdrant data backed up ($QDRANT_SIZE)"
        
        # Restart Qdrant if it was running
        if $QDRANT_RUNNING; then
            log_info "Restarting Qdrant..."
            docker start qdrant
            trap - EXIT
            sleep 3
        fi
    fi
    
    # Documents (optional, can be large)
    if [ -d "documents" ]; then
        DOC_SIZE=$(du -sh documents 2>/dev/null | cut -f1)
        read -p "Backup documents folder ($DOC_SIZE)? (y/N) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            cp -r documents "$BACKUP_PATH/"
            log_ok "Documents backed up"
        else
            log_info "Documents skipped"
        fi
    fi
fi

# ============================================================================
# Create manifest
# ============================================================================
log_info "Creating manifest..."
cat > "$BACKUP_PATH/MANIFEST.txt" << EOFMANIFEST
RAG System Backup
=====================
Created: $(date)
Hostname: $(hostname)
Project: $PROJECT_DIR

Contents:
$(ls -la "$BACKUP_PATH")

Backup Type:
  Full: $FULL_BACKUP
  Data Only: $DATA_ONLY
  Config Only: $CONFIG_ONLY

Sizes:
$(du -sh "$BACKUP_PATH"/* 2>/dev/null)

Total: $(du -sh "$BACKUP_PATH" | cut -f1)
EOFMANIFEST
log_ok "Manifest created"

# ============================================================================
# Compress
# ============================================================================
if $COMPRESS; then
    log_info "Compressing backup..."
    cd "$BACKUP_DIR"
    tar -czf "${BACKUP_NAME}.tar.gz" "$BACKUP_NAME"
    rm -rf "$BACKUP_NAME"
    FINAL_SIZE=$(du -sh "${BACKUP_NAME}.tar.gz" | cut -f1)
    log_ok "Compressed: ${BACKUP_NAME}.tar.gz ($FINAL_SIZE)"
    BACKUP_FILE="$BACKUP_DIR/${BACKUP_NAME}.tar.gz"
else
    FINAL_SIZE=$(du -sh "$BACKUP_PATH" | cut -f1)
    BACKUP_FILE="$BACKUP_PATH"
fi

echo ""
echo "============================================"
echo " Backup Complete"
echo "============================================"
echo ""
echo "Location: $BACKUP_FILE"
echo "Size:     $FINAL_SIZE"
echo ""
echo "Restore with: ./restore.sh $BACKUP_FILE"
