#!/bin/bash
# RAG System - Scheduled Backup
# For use with cron

cd "$(dirname "$0")"
source ./config.env 2>/dev/null || true

BACKUP_DIR="${BACKUP_DIR:-/mnt/dietpi_userdata/rag-backups}"
KEEP_DAYS="${BACKUP_KEEP_DAYS:-7}"
LOG_FILE="$BACKUP_DIR/backup.log"

mkdir -p "$BACKUP_DIR"

echo "$(date): Starting scheduled backup" >> "$LOG_FILE"

# Run backup
./backup.sh --full >> "$LOG_FILE" 2>&1

# Cleanup old backups
if [ "$KEEP_DAYS" -gt 0 ]; then
    find "$BACKUP_DIR" -name "rag-backup-*.tar.gz" -mtime +$KEEP_DAYS -delete
    echo "$(date): Cleaned up backups older than $KEEP_DAYS days" >> "$LOG_FILE"
fi

echo "$(date): Backup complete" >> "$LOG_FILE"
