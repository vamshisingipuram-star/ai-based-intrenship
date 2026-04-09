# Docker Setup Guide for Career Recommendation System

## Overview
This guide explains how to containerize your AI-based Career Recommendation project using Docker.

---

## STEP-BY-STEP INSTRUCTIONS

### STEP 1: Install Docker
**What it is:** Docker is a containerization platform that packages your app with all dependencies.

**For Windows:**
1. Download Docker Desktop from: https://www.docker.com/products/docker-desktop
2. Install and restart your computer
3. Verify installation:
   ```bash
   docker --version
   docker run hello-world
   ```

---

### STEP 2: Understand Your Project Structure
Your project has:
- `src/` - Contains Flask app and Python modules
- `data/` - Contains training CSV data
- `static/` - CSS and JavaScript files
- `templates/` - HTML files
- `requirements.txt` - Python dependencies
- `src/dockerfile` - Docker configuration (we created this)

---

### STEP 3: Build the Docker Image

A Docker image is a blueprint for your application. Build it using:

```bash
# Navigate to your project directory
cd c:/Users/vamsh/OneDrive/Desktop/ai_1

# Build the image
docker build -f src/dockerfile -t career-recommendation:1.0 .
```

**Explanation:**
- `docker build` - Creates an image from Dockerfile
- `-f src/dockerfile` - Specifies which Dockerfile to use
- `-t career-recommendation:1.0` - Tags the image with name:version
- `.` - Build context (current directory)

**What happens:**
1. Docker reads the Dockerfile line by line
2. Downloads Python 3.11 base image
3. Installs system dependencies (tesseract, OpenCV libs)
4. Installs Python packages from requirements.txt
5. Copies your application code
6. Creates a complete image ready to run

---

### STEP 4: Run the Container (Using Docker Compose - RECOMMENDED)

Docker Compose is the easiest way. Run:

```bash
# Start the application
docker-compose up

# To run in background (detached mode)
docker-compose up -d
```

**What it does:**
- Builds the image if not already built
- Creates a container from the image
- Maps port 5000 on your computer to port 5000 in container
- Starts the Flask application

**Access your app:**
Open browser and go to: `http://localhost:5000`

---

### ALTERNATIVE: Run the Container (Using Docker Commands)

If you prefer raw Docker commands instead of compose:

```bash
# Run the container
docker run -p 5000:5000 --name my-career-app career-recommendation:1.0
```

**Explanation:**
- `docker run` - Start a new container
- `-p 5000:5000` - Map ports (HOST:CONTAINER)
- `--name my-career-app` - Give container a friendly name
- `career-recommendation:1.0` - Image name and version

---

### STEP 5: Useful Docker Commands

```bash
# List all images
docker images

# List running containers
docker ps

# List all containers (including stopped)
docker ps -a

# Stop a running container
docker stop my-career-app

# Start a stopped container
docker start my-career-app

# View container logs (useful for debugging)
docker logs my-career-app
docker logs -f my-career-app  # Follow logs in real-time

# Remove a stopped container
docker rm my-career-app

# Remove an image
docker rmi career-recommendation:1.0

# Execute command inside container
docker exec -it my-career-app bash
```

---

## DOCKERFILE BREAKDOWN

Your Dockerfile has 8 main sections:

### Section 1: Base Image
```dockerfile
FROM python:3.11-slim
```
- Starts with lightweight Python 3.11 image (~180MB)
- "slim" version removes unnecessary packages

### Section 2: Metadata
```dockerfile
WORKDIR /app
```
- Sets working directory inside container
- All file operations happen relative to this path

### Section 3: System Dependencies
```dockerfile
RUN apt-get update && apt-get install -y tesseract-ocr
```
- Installs system packages needed by Python libraries
- tesseract - For OCR in resume processing
- libsm6, libxext6 - For OpenCV image processing

### Section 4: Python Dependencies
```dockerfile
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
```
- Copies requirements.txt into container
- Installs all Python packages
- `--no-cache-dir` reduces image size

### Section 5: Copy Application
```dockerfile
COPY . .
```
- Copies entire project into container
- Respects .dockerignore file (excludes unnecessary files)

### Section 6: Expose Port
```dockerfile
EXPOSE 5000
```
- Documents that app listens on port 5000
- Doesn't actually open the port (use `-p` flag when running)

### Section 7: Environment Variables
```dockerfile
ENV FLASK_ENV=production
ENV FLASK_APP=src/app.py
```
- Sets environment variables inside container
- Flask knows where to find your app

### Section 8: Startup Command
```dockerfile
CMD ["python", "-m", "flask", "run", "--host=0.0.0.0"]
```
- Default command when container starts
- `--host=0.0.0.0` allows external access to the app

---

## DOCKER COMPOSE BREAKDOWN

Your `docker-compose.yml` simplifies container management:

```yaml
version: '3.8'  # Docker Compose file format version
services:
  career-app:  # Service name
    build:
      context: .                 # Build from current directory
      dockerfile: src/dockerfile # Use this Dockerfile
    ports:
      - "5000:5000"  # Map port 5000
    environment:
      - FLASK_ENV=production     # Set Flask mode
    restart: unless-stopped      # Auto-restart if crashes
```

Benefits:
- Don't need to remember long docker run commands
- Reproducible across machines
- Easy to scale (add more services later)

---

## COMMON ISSUES & SOLUTIONS

### Issue 1: Port 5000 Already in Use
```bash
# Kill the process using port 5000
# Windows PowerShell:
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# Or use a different port in docker-compose.yml:
ports:
  - "8000:5000"  # Access at http://localhost:8000
```

### Issue 2: Image Build Fails
```bash
# Check if all dependencies are in requirements.txt
# Try rebuilding without cache:
docker build --no-cache -f src/dockerfile -t career-recommendation:1.0 .
```

### Issue 3: App Not Accessible
```bash
# Check if container is running:
docker ps

# View logs for errors:
docker logs my-career-app

# Test connectivity:
curl http://localhost:5000
```

### Issue 4: Permission Denied (Linux/Mac)
```bash
# Add sudo:
sudo docker build -f src/dockerfile -t career-recommendation:1.0 .
sudo docker-compose up
```

---

## PRODUCTION DEPLOYMENT

For deploying to servers:

1. **Push to Docker Registry (Docker Hub):**
```bash
docker login
docker tag career-recommendation:1.0 yourusername/career-recommendation:1.0
docker push yourusername/career-recommendation:1.0
```

2. **On server, pull and run:**
```bash
docker pull yourusername/career-recommendation:1.0
docker run -p 5000:5000 yourusername/career-recommendation:1.0
```

3. **Multiple Instances with Load Balancer:**
Add to docker-compose.yml:
```yaml
version: '3.8'
services:
  career-app-1:
    build: .
    ports:
      - "5001:5000"
  career-app-2:
    build: .
    ports:
      - "5002:5000"
  nginx:
    image: nginx:latest
    ports:
      - "80:80"
    # Configure nginx to load balance between apps
```

---

## DOCKER IMAGE OPTIMIZATION

To keep image size small:

1. **Use multi-stage builds** (for complex projects):
```dockerfile
# Stage 1: Build
FROM python:3.11 as builder
# ... build steps ...

# Stage 2: Runtime (only copy necessary files)
FROM python:3.11-slim
COPY --from=builder /app /app
```

2. **Minimize layers:**
   - Combine RUN commands with `&&`
   - Clean up after installations

3. **Use .dockerignore:**
   - Already created - excludes cache, venv, etc.

---

## SUMMARY

| Task | Command |
|------|---------|
| Build image | `docker build -f src/dockerfile -t career-recommendation:1.0 .` |
| Start app | `docker-compose up` |
| Stop app | `Ctrl+C` (or `docker-compose down`) |
| View logs | `docker logs my-career-app` |
| Pull from registry | `docker pull username/app:1.0` |
| Push to registry | `docker push username/app:1.0` |

---

## NEXT STEPS

1. Build the image: `docker build -f src/dockerfile -t career-recommendation:1.0 .`
2. Run with compose: `docker-compose up`
3. Test at `http://localhost:5000`
4. Use `docker logs` to debug any issues

Good luck! 🚀
