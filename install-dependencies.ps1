# PowerShell script to install AI Service dependencies
# This script handles Windows-specific installation issues

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Installing AI Service Dependencies" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Upgrade pip first
Write-Host "Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip

Write-Host ""
Write-Host "Installing dependencies (this may take a few minutes)..." -ForegroundColor Yellow
Write-Host ""

# Install dependencies one by one to catch any issues
$packages = @(
    "fastapi==0.104.1",
    "uvicorn==0.24.0",
    "pydantic==2.5.0",
    "numpy==1.26.4",
    "pandas==2.0.3",
    "scikit-learn==1.3.2",
    "nltk==3.8.1",
    "python-multipart==0.0.6",
    "python-dotenv==1.0.0",
    "rapidfuzz==3.5.2",
    "requests==2.31.0"
)

foreach ($package in $packages) {
    Write-Host "Installing $package..." -ForegroundColor Cyan
    pip install $package
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Failed to install $package" -ForegroundColor Red
        Write-Host "Trying with --no-cache-dir..." -ForegroundColor Yellow
        pip install --no-cache-dir $package
        if ($LASTEXITCODE -ne 0) {
            Write-Host "ERROR: Failed to install $package" -ForegroundColor Red
            exit 1
        }
    }
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "All dependencies installed successfully!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""
Write-Host "You can now start the AI service with:" -ForegroundColor Yellow
Write-Host "  python app.py" -ForegroundColor White

