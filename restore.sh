#!/bin/bash
# RAG System - Restore Utility
# Restores: scripts, config, lib, cache, Qdrant data, tracking

set -e

log_ok() { echo "[OK] $1"; }
log_err() { echo "[ERROR] $1" >&2; }
log_info() { echo "[INFO] $1"; }

cd "$(dirname "$0")"

# Configuration
QDRANT_DATA_DIR="${QDRANT_DATA_DIR:-/mnt/dietpi_userdata/qdrant}"
PROJECT_DIR="$(pwd)"

show_help() {
    echo "Usage: ./restore.sh <backup-file> [options]"
    echo ""
    echo "Options:"
    echo "  --data         Restore data only"
    echo "  --config       Restore config only"
    echo "  --force        Overwrite without confirmation"
    echo "  --dry-run      Show what would be restored"
    echo "  --help         Show this help"
    echo ""
    echo "Examples:"
    echo "  ./restore.sh /path/to/rag-backup-20240101_120000.tar.gz"
    echo "  ./restore.sh /path/to/backup --data --force"
}

if [ $# -lt 1 ]; then
    show_help
    exit 1
fi

BACKUP_SOURCE="$1"
shift

DATA_ONLY=false
CONFIG_ONLY=false
FORCE=false
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --data) DATA_ONLY=true; shift ;;
        --config) CONFIG_ONLY=true; shift ;;
        --force) FORCE=true; shift ;;
        --dry-run) DRY_RUN=true; shift ;;
        --help|-h) show_help; exit 0 ;;
        *) shift ;;
    esac
done

# Verify backup exists
if [ ! -e "$BACKUP_SOURCE" ]; then
    log_err "Backup not found: $BACKUP_SOURCE"
    exit 1
fi

echo "============================================"
echo " RAG System - Restore"
echo "============================================"
echo ""
echo "Source:  $BACKUP_SOURCE"
echo "Target:  $PROJECT_DIR"
echo "Dry run: $DRY_RUN"
echo ""

# Extract if compressed
TEMP_DIR=""
if [[ "$BACKUP_SOURCE" == *.tar.gz ]]; then
    log_info "Extracting backup..."
    TEMP_DIR=$(mktemp -d)
    tar -xzf "$BACKUP_SOURCE" -C "$TEMP_DIR"
    BACKUP_DIR=$(ls "$TEMP_DIR")
    BACKUP_PATH="$TEMP_DIR/$BACKUP_DIR"
else
    BACKUP_PATH="$BACKUP_SOURCE"
fi

# Show manifest
if [ -f "$BACKUP_PATH/MANIFEST.txt" ]; then
    echo "=== Backup Manifest ==="
    cat "$BACKUP_PATH/MANIFEST.txt"
    echo "======================="
    echo ""
fi

# Confirm restore
if ! $FORCE && ! $DRY_RUN; then
    read -p "Restore this backup? This may overwrite existing data. (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Restore cancelled"
        [ -n "$TEMP_DIR" ] && rm -rf "$TEMP_DIR"
        exit 0
    fi
fi

# ============================================================================
# Restore Config
# ============================================================================
if ! $DATA_ONLY; then
    log_info "Restoring configuration..."
    
    # Scripts
    if [ -d "$BACKUP_PATH/scripts" ]; then
        if $DRY_RUN; then
            echo "  Would restore: scripts/*.sh, *.env, *.md"
        else
            cp -v "$BACKUP_PATH/scripts"/*.sh "$PROJECT_DIR/" 2>/dev/null || true
            # Preserve the current config.env before it is overwritten by the backup's.
            [ -f "$PROJECT_DIR/config.env" ] && cp "$PROJECT_DIR/config.env" "$PROJECT_DIR/config.env.pre-restore" 2>/dev/null || true
            cp -v "$BACKUP_PATH/scripts"/*.env "$PROJECT_DIR/" 2>/dev/null || true
            cp -v "$BACKUP_PATH/scripts"/*.md "$PROJECT_DIR/" 2>/dev/null || true
            chmod +x "$PROJECT_DIR"/*.sh 2>/dev/null || true
            log_ok "Scripts restored"
        fi
    fi
    
    # Python modules
    if [ -d "$BACKUP_PATH/lib" ]; then
        if $DRY_RUN; then
            echo "  Would restore: lib/ ($(ls "$BACKUP_PATH/lib"/*.py 2>/dev/null | wc -l) files)"
        else
            mkdir -p "$PROJECT_DIR/lib"
            cp -r "$BACKUP_PATH/lib"/* "$PROJECT_DIR/lib/"
            log_ok "Python modules restored"
        fi
    fi
fi

# ============================================================================
# Restore Data
# ============================================================================
if ! $CONFIG_ONLY; then
    log_info "Restoring data..."
    
    # Cache
    if [ -d "$BACKUP_PATH/cache" ]; then
        if $DRY_RUN; then
            echo "  Would restore: cache/"
        else
            mkdir -p "$PROJECT_DIR/cache"
            cp -r "$BACKUP_PATH/cache"/* "$PROJECT_DIR/cache/" 2>/dev/null || true
            log_ok "Cache restored"
        fi
    fi
    
    # Tracking
    if [ -d "$BACKUP_PATH/.ingest_tracking" ]; then
        if $DRY_RUN; then
            echo "  Would restore: .ingest_tracking/"
        else
            mkdir -p "$PROJECT_DIR/.ingest_tracking"
            cp -r "$BACKUP_PATH/.ingest_tracking"/* "$PROJECT_DIR/.ingest_tracking/" 2>/dev/null || true
            log_ok "Tracking data restored"
        fi
    fi
    
    # Qdrant data
    if [ -d "$BACKUP_PATH/qdrant" ]; then
        if $DRY_RUN; then
            echo "  Would restore: Qdrant data to $QDRANT_DATA_DIR"
        else
            log_info "Restoring Qdrant data..."
            
            # Stop Qdrant if running
            if docker ps --format '{{.Names}}' | grep -q "^qdrant$"; then
                log_info "Stopping Qdrant..."
                docker stop qdrant
                sleep 2
            fi
            
            # Restore data (guard against an empty or root path before rm -rf)
            if [ -z "$QDRANT_DATA_DIR" ] || [ "$QDRANT_DATA_DIR" = "/" ]; then
                log_err "Refusing to wipe unsafe QDRANT_DATA_DIR='$QDRANT_DATA_DIR'"
                [ -n "$TEMP_DIR" ] && rm -rf "$TEMP_DIR"
                exit 1
            fi
            mkdir -p "$QDRANT_DATA_DIR"
            rm -rf "$QDRANT_DATA_DIR"/*
            cp -r "$BACKUP_PATH/qdrant"/* "$QDRANT_DATA_DIR/"
            chmod -R 777 "$QDRANT_DATA_DIR"
            log_ok "Qdrant data restored"
            
            # Restart Qdrant
            if docker ps -a --format '{{.Names}}' | grep -q "^qdrant$"; then
                log_info "Starting Qdrant..."
                docker start qdrant
                sleep 5
            fi
        fi
    fi
    
    # Documents
    if [ -d "$BACKUP_PATH/documents" ]; then
        if $DRY_RUN; then
            echo "  Would restore: documents/"
        else
            mkdir -p "$PROJECT_DIR/documents"
            cp -r "$BACKUP_PATH/documents"/* "$PROJECT_DIR/documents/" 2>/dev/null || true
            log_ok "Documents restored"
        fi
    fi
fi

# Cleanup temp
if [ -n "$TEMP_DIR" ]; then
    rm -rf "$TEMP_DIR"
fi

if $DRY_RUN; then
    echo ""
    echo "Dry run complete. No changes made."
else
    echo ""
    echo "============================================"
    echo " Restore Complete"
    echo "============================================"
    echo ""
    echo "Verify with: ./status.sh"
fi
