# AI-Based Minor Detection and Selective Privacy Protection System

This project is a production-grade web application that demonstrates an AI-powered privacy protection system for minors on social media images.

## Features
- **Face Detection**: Uses MTCNN to detect faces in uploaded images.
- **Age Classification**: Custom PyTorch CNN to classify faces as Child (0-18) or Adult (18+).
- **Selective Privacy**: Blurs faces of minors for everyone except the uploader.
- **Social Media Simulation**: User authentication, image uploads, and gallery.

## Tech Stack
- **Backend**: Python 3.11, Flask
- **Frontend**: HTML, CSS, JavaScript (Bootstrap 5)
- **AI/ML**: PyTorch, MTCNN, OpenCV
- **Database**: SQLite (Production can easily switch to PostgreSQL)
- **Deployment**: Docker, Gunicorn

## Setup Instructions
1. Clone the repository:
   ```bash
   git clone https://github.com/aishwaryavarma1305/AI-Based-Minor-Detection-and-Selective-Privacy-Protection-System.git
   ```
2. Install dependencies: `pip install -r requirements.txt`
3. Run the application: `python run.py`
4. Access via `http://localhost:5001`

## Docker Deployment
```bash
docker-compose up --build
```
