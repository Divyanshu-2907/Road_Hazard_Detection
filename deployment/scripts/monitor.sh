#!/bin/bash

# Road Hazard Detection Monitoring Script
# This script monitors the health and performance of the application

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
PROJECT_NAME="road-hazard-detection"
LOG_FILE="./logs/monitor.log"
ALERT_THRESHOLD_CPU=80
ALERT_THRESHOLD_MEMORY=85
ALERT_THRESHOLD_DISK=90

# Logging functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1" | tee -a "$LOG_FILE"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1" | tee -a "$LOG_FILE"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1" | tee -a "$LOG_FILE"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1" | tee -a "$LOG_FILE"
}

# Create log directory
create_log_dir() {
    mkdir -p "$(dirname "$LOG_FILE")"
}

# Check Docker containers status
check_containers() {
    log_info "Checking Docker containers status..."
    
    local containers=("road_hazard_postgres" "road_hazard_redis" "road_hazard_backend" "road_hazard_nginx")
    local all_healthy=true
    
    for container in "${containers[@]}"; do
        if docker ps --format "table {{.Names}}\t{{.Status}}" | grep -q "$container.*Up"; then
            log_success "✓ $container is running"
        else
            log_error "✗ $container is not running"
            all_healthy=false
        fi
    done
    
    if [ "$all_healthy" = true ]; then
        log_success "All containers are healthy"
        return 0
    else
        log_error "Some containers are not running"
        return 1
    fi
}

# Check service endpoints
check_endpoints() {
    log_info "Checking service endpoints..."
    
    local endpoints=(
        "http://localhost:8000/health:Backend Health"
        "http://localhost:5555:Flower Monitoring"
        "http://localhost:9090/-/healthy:Prometheus"
        "http://localhost:3000/api/health:Grafana"
    )
    
    local all_healthy=true
    
    for endpoint_info in "${endpoints[@]}"; do
        local endpoint="${endpoint_info%:*}"
        local service="${endpoint_info#*:}"
        
        if curl -f -s --max-time 10 "$endpoint" > /dev/null 2>&1; then
            log_success "✓ $service is responding"
        else
            log_error "✗ $service is not responding"
            all_healthy=false
        fi
    done
    
    if [ "$all_healthy" = true ]; then
        log_success "All endpoints are healthy"
        return 0
    else
        log_error "Some endpoints are not responding"
        return 1
    fi
}

# Check system resources
check_system_resources() {
    log_info "Checking system resources..."
    
    # CPU usage
    local cpu_usage=$(top -bn1 | grep "Cpu(s)" | sed "s/.*, *\([0-9.]*\)%* id.*/\1/" | awk '{print 100 - $1}')
    cpu_usage=${cpu_usage%.*}  # Remove decimal part
    
    if [ "$cpu_usage" -gt "$ALERT_THRESHOLD_CPU" ]; then
        log_warning "High CPU usage: ${cpu_usage}%"
    else
        log_success "CPU usage: ${cpu_usage}%"
    fi
    
    # Memory usage
    local memory_usage=$(free | grep Mem | awk '{printf "%.0f", $3/$2 * 100.0}')
    
    if [ "$memory_usage" -gt "$ALERT_THRESHOLD_MEMORY" ]; then
        log_warning "High memory usage: ${memory_usage}%"
    else
        log_success "Memory usage: ${memory_usage}%"
    fi
    
    # Disk usage
    local disk_usage=$(df / | tail -1 | awk '{print $5}' | sed 's/%//')
    
    if [ "$disk_usage" -gt "$ALERT_THRESHOLD_DISK" ]; then
        log_warning "High disk usage: ${disk_usage}%"
    else
        log_success "Disk usage: ${disk_usage}%"
    fi
}

# Check Docker resource usage
check_docker_resources() {
    log_info "Checking Docker container resource usage..."
    
    echo ""
    echo "Docker Container Resource Usage:"
    echo "=============================="
    docker stats --no-stream --format "table {{.Container}}\t{{.CPUPerc}}\t{{.MemUsage}}\t{{.MemPerc}}"
}

# Check database connections
check_database() {
    log_info "Checking database connections..."
    
    # Check PostgreSQL connections
    if docker exec road_hazard_postgres pg_isready -U postgres -d road_hazard_db > /dev/null 2>&1; then
        local connections=$(docker exec road_hazard_postgres psql -U postgres -d road_hazard_db -t -c "SELECT count(*) FROM pg_stat_activity;" 2>/dev/null | xargs)
        local max_connections=$(docker exec road_hazard_postgres psql -U postgres -d road_hazard_db -t -c "SELECT setting FROM pg_settings WHERE name='max_connections';" 2>/dev/null | xargs)
        
        log_success "Database connections: $connections/$max_connections"
        
        # Check for long-running queries
        local long_queries=$(docker exec road_hazard_postgres psql -U postgres -d road_hazard_db -t -c "SELECT count(*) FROM pg_stat_activity WHERE state = 'active' AND query_start < now() - interval '5 minutes';" 2>/dev/null | xargs)
        
        if [ "$long_queries" -gt 0 ]; then
            log_warning "Found $long_queries long-running queries"
        fi
    else
        log_error "Database is not ready"
        return 1
    fi
}

# Check Redis status
check_redis() {
    log_info "Checking Redis status..."
    
    if docker exec road_hazard_redis redis-cli ping > /dev/null 2>&1; then
        local redis_memory=$(docker exec road_hazard_redis redis-cli info memory | grep "used_memory_human" | cut -d: -f2 | tr -d '\r')
        local redis_clients=$(docker exec road_hazard_redis redis-cli info clients | grep "connected_clients" | cut -d: -f2 | tr -d '\r')
        
        log_success "Redis is responding"
        log_info "Redis memory usage: $redis_memory"
        log_info "Redis clients: $redis_clients"
    else
        log_error "Redis is not responding"
        return 1
    fi
}

# Check application logs for errors
check_application_logs() {
    log_info "Checking application logs for errors..."
    
    local error_count=0
    
    # Check backend logs
    local backend_errors=$(docker logs road_hazard_backend --since=1h 2>&1 | grep -i "error\|exception\|failed" | wc -l)
    if [ "$backend_errors" -gt 0 ]; then
        log_warning "Found $backend_errors errors in backend logs (last hour)"
        error_count=$((error_count + backend_errors))
    fi
    
    # Check celery worker logs
    local celery_errors=$(docker logs road_hazard_celery_worker --since=1h 2>&1 | grep -i "error\|exception\|failed" | wc -l)
    if [ "$celery_errors" -gt 0 ]; then
        log_warning "Found $celery_errors errors in celery logs (last hour)"
        error_count=$((error_count + celery_errors))
    fi
    
    if [ "$error_count" -eq 0 ]; then
        log_success "No errors found in application logs (last hour)"
    fi
}

# Check SSL certificate expiry
check_ssl_certificates() {
    log_info "Checking SSL certificates..."
    
    local cert_file="deployment/nginx/ssl/cert.pem"
    
    if [ -f "$cert_file" ]; then
        local expiry_date=$(openssl x509 -in "$cert_file" -noout -enddate | cut -d= -f2)
        local expiry_timestamp=$(date -d "$expiry_date" +%s)
        local current_timestamp=$(date +%s)
        local days_until_expiry=$(( (expiry_timestamp - current_timestamp) / 86400 ))
        
        if [ "$days_until_expiry" -lt 30 ]; then
            log_warning "SSL certificate expires in $days_until_expiry days"
        else
            log_success "SSL certificate expires in $days_until_expiry days"
        fi
    else
        log_warning "SSL certificate not found"
    fi
}

# Generate monitoring report
generate_report() {
    local report_file="./logs/monitor_report_$(date +%Y%m%d_%H%M%S).txt"
    
    log_info "Generating monitoring report: $report_file"
    
    cat > "$report_file" << EOF
Road Hazard Detection Monitoring Report
========================================
Report Date: $(date)
Hostname: $(hostname)

Container Status:
$(docker ps --format "table {{.Names}}\t{{.Status}}")

System Resources:
CPU Usage: $(top -bn1 | grep "Cpu(s)" | sed "s/.*, *\([0-9.]*\)%* id.*/\1/" | awk '{print 100 - $1}')%
Memory Usage: $(free | grep Mem | awk '{printf "%.0f", $3/$2 * 100.0}')%
Disk Usage: $(df / | tail -1 | awk '{print $5}')

Docker Resource Usage:
$(docker stats --no-stream --format "table {{.Container}}\t{{.CPUPerc}}\t{{.MemUsage}}\t{{.MemPerc}}")

Database Status:
$(docker exec road_hazard_postgres pg_isready -U postgres -d road_hazard_db 2>/dev/null && echo "Healthy" || echo "Unhealthy")

Redis Status:
$(docker exec road_hazard_redis redis-cli ping 2>/dev/null || echo "Unhealthy")

Recent Errors:
$(docker logs road_hazard_backend --since=1h 2>&1 | grep -i "error\|exception\|failed" | tail -5)

EOF
    
    log_success "Monitoring report generated: $report_file"
}

# Send alert (placeholder for email/SMS integration)
send_alert() {
    local message="$1"
    local severity="$2"
    
    log_warning "ALERT: $message"
    
    # Placeholder for alert integration
    # Could send email, SMS, or push notification
    # Example: curl -X POST "https://api.slack.com/webhooks/..." -d "{'text':'$message'}"
}

# Continuous monitoring mode
continuous_monitor() {
    local interval="${1:-300}"  # Default 5 minutes
    
    log_info "Starting continuous monitoring (interval: ${interval}s)"
    log_info "Press Ctrl+C to stop monitoring"
    
    while true; do
        echo ""
        log_info "=== Monitoring Check - $(date) ==="
        
        local overall_status=0
        
        check_containers || overall_status=1
        check_endpoints || overall_status=1
        check_system_resources
        check_database || overall_status=1
        check_redis || overall_status=1
        check_application_logs
        check_ssl_certificates
        
        if [ "$overall_status" -eq 0 ]; then
            log_success "Overall system status: HEALTHY"
        else
            log_error "Overall system status: UNHEALTHY"
            send_alert "System health check failed on $(hostname)" "critical"
        fi
        
        echo ""
        log_info "Next check in ${interval} seconds..."
        sleep "$interval"
    done
}

# Main monitoring function
main() {
    echo "=========================================="
    echo "Road Hazard Detection Monitoring Script"
    echo "=========================================="
    echo ""
    
    create_log_dir
    
    # Parse command line arguments
    case "${1:-check}" in
        "check")
            check_containers
            check_endpoints
            check_system_resources
            check_database
            check_redis
            check_application_logs
            check_ssl_certificates
            check_docker_resources
            generate_report
            log_success "Monitoring check completed"
            ;;
        "containers")
            check_containers
            ;;
        "endpoints")
            check_endpoints
            ;;
        "resources")
            check_system_resources
            check_docker_resources
            ;;
        "database")
            check_database
            ;;
        "redis")
            check_redis
            ;;
        "logs")
            check_application_logs
            ;;
        "ssl")
            check_ssl_certificates
            ;;
        "continuous")
            continuous_monitor "${2:-300}"
            ;;
        "report")
            generate_report
            ;;
        *)
            echo "Usage: $0 {check|containers|endpoints|resources|database|redis|logs|ssl|continuous|report}"
            echo ""
            echo "Commands:"
            echo "  check      - Full health check of all components"
            echo "  containers - Check Docker container status"
            echo "  endpoints   - Check service endpoints"
            echo "  resources  - Check system and Docker resource usage"
            echo "  database   - Check database status and connections"
            echo "  redis      - Check Redis status"
            echo "  logs       - Check application logs for errors"
            echo "  ssl        - Check SSL certificate expiry"
            echo "  continuous - Start continuous monitoring (interval in seconds)"
            echo "  report     - Generate monitoring report"
            echo ""
            echo "Examples:"
            echo "  $0 check                    # Full health check"
            echo "  $0 continuous 60            # Monitor every 60 seconds"
            echo "  $0 resources                # Check resource usage only"
            exit 1
            ;;
    esac
}

# Run main function with all arguments
main "$@"
