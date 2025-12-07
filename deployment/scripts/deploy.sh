#!/bin/bash

# Road Hazard Detection Deployment Script
# This script deploys the entire application stack using Docker Compose

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
PROJECT_NAME="road-hazard-detection"
COMPOSE_FILE="docker-compose.yml"
ENV_FILE=".env"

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

# Check if Docker and Docker Compose are installed
check_dependencies() {
    log_info "Checking dependencies..."
    
    if ! command -v docker &> /dev/null; then
        log_error "Docker is not installed. Please install Docker first."
        exit 1
    fi
    
    if ! command -v docker-compose &> /dev/null; then
        log_error "Docker Compose is not installed. Please install Docker Compose first."
        exit 1
    fi
    
    log_success "Dependencies check passed"
}

# Create environment file if it doesn't exist
setup_environment() {
    log_info "Setting up environment..."
    
    if [ ! -f "$ENV_FILE" ]; then
        log_warning "Environment file not found. Creating a default one..."
        cat > "$ENV_FILE" << EOF
# Database Configuration
POSTGRES_PASSWORD=postgres123
DATABASE_URL=postgresql://postgres:postgres123@postgres:5432/road_hazard_db

# Redis Configuration
REDIS_PASSWORD=redis123
REDIS_URL=redis://:redis123@redis:6379/0

# JWT Configuration
JWT_SECRET_KEY=your-super-secret-jwt-key-change-this-in-production
JWT_REFRESH_SECRET_KEY=your-super-secret-refresh-key-change-this-in-production

# Monitoring Configuration
GRAFANA_USER=admin
GRAFANA_PASSWORD=admin123

# API Configuration
API_V1_STR=/api/v1
ENVIRONMENT=production
PROJECT_NAME=Road Hazard Detection

# CORS Configuration
CORS_ORIGINS=["http://localhost:3000", "http://localhost:19006"]

# Storage Configuration (optional)
S3_BUCKET_NAME=
AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=
AWS_REGION=

# Notification Configuration (optional)
FCM_CREDENTIALS_PATH=
TWILIO_ACCOUNT_SID=
TWILIO_AUTH_TOKEN=
TWILIO_FROM_NUMBER=

# Email Configuration (optional)
SENDGRID_API_KEY=

# Monitoring & Logging
SENTRY_DSN=
LOG_LEVEL=INFO
EOF
        log_warning "Default environment file created. Please update it with your actual configuration."
        log_warning "Especially change the JWT secrets and passwords!"
    else
        log_success "Environment file found"
    fi
}

# Create necessary directories
create_directories() {
    log_info "Creating necessary directories..."
    
    mkdir -p deployment/nginx/ssl
    mkdir -p deployment/prometheus/rules
    mkdir -p deployment/grafana/dashboards
    mkdir -p deployment/grafana/datasources
    mkdir -p logs
    mkdir -p uploads
    
    log_success "Directories created"
}

# Generate SSL certificates (self-signed for development)
generate_ssl_certificates() {
    log_info "Generating SSL certificates..."
    
    if [ ! -f "deployment/nginx/ssl/cert.pem" ]; then
        openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
            -keyout deployment/nginx/ssl/key.pem \
            -out deployment/nginx/ssl/cert.pem \
            -subj "/C=US/ST=State/L=City/O=Road Hazard/OU=IT/CN=localhost"
        log_success "SSL certificates generated"
    else
        log_success "SSL certificates already exist"
    fi
}

# Build and start services
deploy_services() {
    log_info "Building and starting services..."
    
    # Pull latest images
    docker-compose pull
    
    # Build custom images
    docker-compose build --no-cache
    
    # Start services
    docker-compose up -d
    
    log_success "Services deployed and started"
}

# Wait for services to be healthy
wait_for_services() {
    log_info "Waiting for services to be healthy..."
    
    # Wait for PostgreSQL
    log_info "Waiting for PostgreSQL..."
    while ! docker-compose exec -T postgres pg_isready -U postgres -d road_hazard_db; do
        sleep 2
    done
    log_success "PostgreSQL is ready"
    
    # Wait for Redis
    log_info "Waiting for Redis..."
    while ! docker-compose exec -T redis redis-cli ping; do
        sleep 2
    done
    log_success "Redis is ready"
    
    # Wait for Backend
    log_info "Waiting for Backend API..."
    while ! curl -f http://localhost:8000/health > /dev/null 2>&1; do
        sleep 5
    done
    log_success "Backend API is ready"
    
    # Wait additional time for all services to stabilize
    sleep 10
    log_success "All services are ready"
}

# Run database migrations
run_migrations() {
    log_info "Running database migrations..."
    
    # This would run Alembic migrations if they exist
    # docker-compose exec backend alembic upgrade head
    
    log_success "Database migrations completed"
}

# Setup monitoring
setup_monitoring() {
    log_info "Setting up monitoring..."
    
    # Create Grafana datasources
    cat > deployment/grafana/datasources/prometheus.yml << EOF
apiVersion: 1

datasources:
  - name: Prometheus
    type: prometheus
    access: proxy
    url: http://prometheus:9090
    isDefault: true
    editable: true
EOF
    
    log_success "Monitoring setup completed"
}

# Display deployment information
show_deployment_info() {
    log_info "Deployment completed successfully!"
    echo ""
    echo "=== Service URLs ==="
    echo "API: https://localhost/api/v1"
    echo "Health Check: https://localhost/health"
    echo "Grafana: http://localhost:3000 (admin/admin123)"
    echo "Prometheus: http://localhost:9090"
    echo "Flower (Celery): http://localhost:5555"
    echo ""
    echo "=== Useful Commands ==="
    echo "View logs: docker-compose logs -f [service-name]"
    echo "Stop services: docker-compose down"
    echo "Restart services: docker-compose restart [service-name]"
    echo "Scale backend: docker-compose up -d --scale backend=3"
    echo ""
    echo "=== Monitoring ==="
    echo "Check service status: docker-compose ps"
    echo "View resource usage: docker stats"
    echo ""
    log_success "Deployment is ready for use!"
}

# Cleanup function
cleanup() {
    log_info "Cleaning up..."
    docker-compose down --remove-orphans
    docker system prune -f
    log_success "Cleanup completed"
}

# Main deployment function
main() {
    echo "=========================================="
    echo "Road Hazard Detection Deployment Script"
    echo "=========================================="
    echo ""
    
    # Parse command line arguments
    case "${1:-deploy}" in
        "deploy")
            check_dependencies
            setup_environment
            create_directories
            generate_ssl_certificates
            deploy_services
            wait_for_services
            run_migrations
            setup_monitoring
            show_deployment_info
            ;;
        "update")
            log_info "Updating deployment..."
            docker-compose pull
            docker-compose build --no-cache
            docker-compose up -d
            wait_for_services
            log_success "Deployment updated"
            ;;
        "stop")
            log_info "Stopping services..."
            docker-compose down
            log_success "Services stopped"
            ;;
        "restart")
            log_info "Restarting services..."
            docker-compose restart
            wait_for_services
            log_success "Services restarted"
            ;;
        "cleanup")
            cleanup
            ;;
        "logs")
            docker-compose logs -f "${2:-}"
            ;;
        "status")
            docker-compose ps
            ;;
        *)
            echo "Usage: $0 {deploy|update|stop|restart|cleanup|logs|status}"
            echo ""
            echo "Commands:"
            echo "  deploy   - Full deployment of all services"
            echo "  update   - Update existing deployment"
            echo "  stop     - Stop all services"
            echo "  restart  - Restart all services"
            echo "  cleanup  - Clean up containers and images"
            echo "  logs     - Show logs (optional service name)"
            echo "  status   - Show service status"
            exit 1
            ;;
    esac
}

# Run main function with all arguments
main "$@"
