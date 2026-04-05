import os
from datetime import timedelta

class Config:
    # Project Paths (Define first for resolution)
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    UPLOAD_FOLDER = os.path.join(PROJECT_ROOT, 'app', 'static', 'uploads')
    PROCESSED_FOLDER = os.path.join(PROJECT_ROOT, 'app', 'static', 'processed')
    MODEL_DIR = os.path.join(PROJECT_ROOT, 'saved_models')

    # Flask configuration
    SECRET_KEY = os.environ.get('SECRET_KEY', 'dev-key-12345-replace-in-production')
    
    # Absolute DB path for industrial-grade stability
    db_relative_path = os.environ.get('DATABASE_URL', 'sqlite:///site.db')
    if db_relative_path.startswith('sqlite:///'):
        db_filename = db_relative_path.replace('sqlite:///', '')
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{os.path.join(PROJECT_ROOT, db_filename)}"
    else:
        SQLALCHEMY_DATABASE_URI = db_relative_path
    
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    # ML Parameters
    # AI Sensitivity Parameters (Lower = More Sensitive to Minors)
    AGE_MODEL_PATH = os.path.join(MODEL_DIR, 'age_classifier_best.pth')
    CHILD_THRESHOLD = 0.20
    FACE_PADDING = 0.2
    
    # Allowed file extensions
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp'}

    @staticmethod
    def init_app(app):
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        os.makedirs(app.config['PROCESSED_FOLDER'], exist_ok=True)
