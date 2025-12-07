#!/bin/bash

# Road Hazard Detection Backup Script
# This script creates backups of the database and important files

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
PROJECT_NAME="road-hazard-detection"
BACKUP_DIR="./backups"
DATE=$(date +%Y%m%d_%H%M%S)
CONTAINER_NAME="road_hazard_postgres"

# Logging functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Create backup directory
create_backup_dir() {
    log_info "Creating backup directory..."
    
    mkdir -p "$BACKUP_DIR"
    mkdir -p "$BACKUP_DIR/database"
    mkdir -p "$BACKUP_DIR/configs"
    mkdir -p "$BACKUP_DIR/uploads"
    
    log_success "Backup directory created"
}

# Backup PostgreSQL database
backup_database() {
    log_info "Backing up PostgreSQL database..."
    
    local backup_file="$BACKUP_DIR/database/postgres_backup_$DATE.sql"
    
    # Check if container is running
    if ! docker ps | grep -q "$CONTAINER_NAME"; then
        log_error "PostgreSQL container is not running"
        return 1
    fi
    
    # Create database backup
    docker exec "$CONTAINER_NAME" pg_dump -U postgres -d road_hazard_db > "$backup_file"
    
    # Compress the backup
    gzip "$backup_file"
    
    log_success "Database backup created: ${backup_file}.gz"
}

# Backup application configurations
backup_configs() {
    log_info "Backing up configuration files..."
    
    local config_backup="$BACKUP_DIR/configs/configs_$DATE.tar.gz"
    
    # Backup important configuration files
    tar -czf "$config_backup" \
        .env \
        docker-compose.yml \
        deployment/ \
        backend/requirements.txt \
        mobile-app/package.json \
        mobile-app/src/config/ 2>/dev/null || true
    
    log_success "Configuration backup created: $config_backup"
}

# Backup uploaded files
backup_uploads() {
    log_info "Backing up uploaded files..."
    
    local upload_backup="$BACKUP_DIR/uploads/uploads_$DATE.tar.gz"
    
    # Create uploads backup if directory exists
    if [ -d "uploads" ]; then
        tar -czf "$upload_backup" uploads/
        log_success "Uploads backup created: $upload_backup"
    else
        log_warning "No uploads directory found, skipping"
    fi
}

# Backup Docker volumes
backup_volumes() {
    log_info "Backing up Docker volumes..."
    
    local volume_backup="$BACKUP_DIR/volumes_$DATE.tar.gz"
    
    # Backup important Docker volumes
    docker run --rm \
        -v road_hazard_detection_postgres_data:/data \
        -v road_hazard_detection_redis_data:/redis \
        -v "$BACKUP_DIR":/backup \
        alpine tar czf /backup/volumes_$DATE.tar.gz -C / data redis
    
    log_success "Docker volumes backup created: $volume_backup"
}

# Clean old backups
cleanup_old_backups() {
    log_info "Cleaning up old backups..."
    
    # Keep backups for 7 days
    find "$BACKUP_DIR" -name "*.gz" -mtime +7 -delete
    find "$BACKUP_DIR" -name "*.sql" -mtime +7 -delete
    
    log_success "Old backups cleaned up"
}

# Restore database
restore_database() {
    local backup_file="$1"
    
    if [ -z "$backup_file" ]; then
        log_error "Please provide backup file path"
        return 1
    fi
    
    log_info "Restoring database from: $backup_file"
    
    # Check if container is running
    if ! docker ps | grep -q "$CONTAINER_NAME"; then
        log_error "PostgreSQL container is not running"
        return 1
    fi
    
    # Decompress if needed
    if [[ $backup_file == *.gz ]]; then
        gunzip -c "$backup_file" | docker exec -i "$CONTAINER_NAME" psql -U postgres -d road_hazard_db
    else
        docker exec -i "$CONTAINER_NAME" psql -U postgres -d road_hazard_db < "$backup_file"
    fi
    
    log_success "Database restored successfully"
}

# List available backups
list_backups() {
    log_info "Available backups:"
    echo ""
    
    if [ -d "$BACKUP_DIR" ]; then
        find "$BACKUP_DIR" -name "*.gz" -o -name "*.sql" | sort -r
    else
        log_warning "No backup directory found"
    fi
}

# Verify backup integrity
verify_backup() {
    local backup_file="$1"
    
    if [ -z "$backup_file" ]; then
        log_error "Please provide backup file path"
        return 1
    fi
    
    log_info "Verifying backup: $backup_file"
    
    if [ ! -f "$backup_file" ]; then
        log_error "Backup file not found"
        return 1
    fi
    
    # Check file size
    local file_size=$(stat -f%z "$backup_file" 2>/dev/null || stat -c%s "$backup_file" 2>/dev/null)
    
    if [ "$file_size" -eq 0 ]; then
        log_error "Backup file is empty"
        return 1
    fi
    
    # Test gzip integrity if compressed
    if [[ $backup_file == *.gz ]]; then
        if ! gzip -t "$backup_file" 2>/dev/null; then
            log_error "Backup file is corrupted"
            return 1
        fi
    fi
    
    log_success "Backup verification passed"
}

# Create backup summary
backup_summary() {
    log_info "Creating backup summary..."
    
    local summary_file="$BACKUP_DIR/backup_summary_$DATE.txt"
    
    cat > "$summary_file" << EOF
Road Hazard Detection Backup Summary
=====================================
Backup Date: $(date)
Backup Type: Full

Files Created:
$(find "$BACKUP_DIR" -name "*$DATE*" -type f | sort)

System Information:
- Docker Version: $(docker --version)
- Docker Compose Version: $(docker-compose --version)
- Host: $(hostname)
- OS: $(uname -a)

Database Information:
- PostgreSQL Version: $(docker exec $CONTAINER_NAME psql -U postgres -d road_hazard_db -t -c "SELECT version();" 2>/dev/null | head -1 | xargs)
- Database Size: $(docker exec $CONTAINER_NAME psql -U postgres -d road_hazard_db -t -c "SELECT pg_size_pretty(pg_database_size('road_hazard_db'));" 2>/dev/null | xargs)

EOF
    
    log_success "Backup summary created: $summary_file"
}

# Main backup function
main() {
    echo "=========================================="
    echo "Road Hazard Detection Backup Script"
    echo "=========================================="
    echo ""
    
    # Parse command line arguments
    case "${1:-backup}" in
        "backup")
            create_backup_dir
            backup_database
            backup_configs
            backup_uploads
            backup_volumes
            backup_summary
            cleanup_old_backups
            log_success "Full backup completed successfully!"
            echo ""
            echo "Backup location: $BACKUP_DIR"
            echo "Backup date: $DATE"
            ;;
        "restore")
            restore_database "$2"
            ;;
        "list")
            list_backups
            ;;
        "verify")
            verify_backup "$2"
            ;;
        "database")
            create_backup_dir
            backup_database
            ;;
        "configs")
            create_backup_dir
            backup_configs
            ;;
        "uploads")
            create_backup_dir
            backup_uploads
            ;;
        "volumes")
            create_backup_dir
            backup_volumes
            ;;
        "cleanup")
            cleanup_old_backups
            ;;
        *)
            echo "Usage: $0 {backup|restore|list|verify|database|configs|uploads|volumes|cleanup}"
            echo ""
            echo "Commands:"
            echo "  backup    - Create full backup of all components"
            echo "  restore   - Restore database from backup file"
            echo "  list      - List available backups"
            echo "  verify    - Verify backup integrity"
            echo "  database  - Backup only database"
            echo "  configs   - Backup only configuration files"
            echo "  uploads   - Backup only uploaded files"
            echo "  volumes   - Backup only Docker volumes"
            echo "  cleanup   - Clean up old backups"
            echo ""
            echo "Examples:"
            echo "  $0 backup                    # Full backup"
            echo "  $0 restore backup_file.sql  # Restore database"
            echo "  $0 verify backup_file.gz     # Verify backup"
            exit 1
            ;;
    esac
}

# Run main function with all arguments
main "$@"
