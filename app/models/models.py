from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime, timezone

db = SQLAlchemy()

class User(db.Model, UserMixin):
    """Stores user credentials and profile information."""
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    images = db.relationship('Image', backref='uploader', lazy=True)
    privacy_settings = db.relationship('PrivacySetting', backref='user', uselist=False)

class Image(db.Model):
    """Represents an uploaded image and its processing status."""
    id = db.Column(db.Integer, primary_key=True)
    uploader_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    filename = db.Column(db.String(255), nullable=False)
    upload_date = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    faces = db.relationship('Face', backref='image', lazy=True)

class Face(db.Model):
    """Stores metadata for detected faces and their age classification."""
    id = db.Column(db.Integer, primary_key=True)
    image_id = db.Column(db.Integer, db.ForeignKey('image.id'), nullable=False)
    bounding_box = db.Column(db.String(100), nullable=False)
    age_class = db.Column(db.String(20), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    landmarks = db.Column(db.Text, nullable=True)

class PrivacySetting(db.Model):
    """Stores AI classification thresholds and protection parameters."""
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), unique=True, nullable=False)
    child_threshold = db.Column(db.Float, default=0.45)
    blur_intensity = db.Column(db.Integer, default=21)

