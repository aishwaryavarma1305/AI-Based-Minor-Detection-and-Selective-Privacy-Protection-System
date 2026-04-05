from flask import Blueprint, request, jsonify, current_app, send_from_directory
from flask_login import login_required, current_user
from werkzeug.utils import secure_filename
import os
import uuid
import json
import logging
from ..models.models import db, Image as DBImage, Face as DBFace
from ..ml.inference_pipeline import InferencePipeline

# Configure logging
logger = logging.getLogger(__name__)

api_bp = Blueprint('api', __name__)

# Lazy loaded pipeline singleton instance
_pipeline = None

def get_pipeline():
    """Singleton pattern to load ML pipeline once."""
    global _pipeline
    if _pipeline is None:
        model_path = current_app.config['AGE_MODEL_PATH']
        logger.info(f"Loading inference pipeline from: {model_path}")
        _pipeline = InferencePipeline(model_path=model_path)
    return _pipeline

def allowed_file(filename):
    """Check if the file has an allowed extension."""
    allowed = current_app.config['ALLOWED_EXTENSIONS']
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed

def serve_requested_image(image_id, as_attachment=False, force_blur=False):
    """Helper to serve either original or blurred image based on uploader status or settings."""
    img_record = db.session.get(DBImage, image_id)
    if not img_record:
        return jsonify({'error': 'Image record not found'}), 404
        
    # Permission check: Only uploader can see original
    is_uploader = current_user.is_authenticated and current_user.id == img_record.uploader_id
    
    if is_uploader and not force_blur:
        original_path = os.path.join(current_app.config['UPLOAD_FOLDER'], img_record.filename)
        if os.path.exists(original_path):
            return send_from_directory(current_app.config['UPLOAD_FOLDER'], img_record.filename, as_attachment=as_attachment)
    
    # Processed filename (Industrial approach: cache by user's setting hash or just re-process if missing)
    processed_filename = f"blurred_{img_record.filename}"
    processed_path = os.path.join(current_app.config['PROCESSED_FOLDER'], processed_filename)
    
    if not os.path.exists(processed_path):
        original_path = os.path.join(current_app.config['UPLOAD_FOLDER'], img_record.filename)
        if not os.path.exists(original_path):
            return jsonify({'error': 'Original image missing'}), 404
            
        logger.info(f"Generating blurred version for image {image_id}")
        
        # Load uploader settings
        from ..models.models import User
        uploader = db.session.get(User, img_record.uploader_id)
        settings = uploader.privacy_settings if uploader else None
        
        pipeline = get_pipeline()
        _, blurred_img = pipeline.process_image(
            original_path, 
            blur_minors=True,
            child_threshold=settings.child_threshold if settings else None,
            blur_intensity=settings.blur_intensity if settings else None
        )
        pipeline.save_processed_image(blurred_img, processed_path)
        
    return send_from_directory(current_app.config['PROCESSED_FOLDER'], processed_filename, as_attachment=as_attachment)

@api_bp.route('/upload', methods=['POST'])
@login_required
def upload_image():
    """Handles single or multiple image uploads, face detection, and privacy classification."""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image part'}), 400
            
        files = request.files.getlist('image')
        if not files or all(f.filename == '' for f in files):
            return jsonify({'error': 'No selected files'}), 400
            
        processed_results = []
        pipeline = get_pipeline()
        # Fetch user-specific settings or use global sensitivity default
        settings = current_user.privacy_settings
        threshold = settings.child_threshold if settings else current_app.config['CHILD_THRESHOLD']
        
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                unique_filename = f"{uuid.uuid4().hex}_{filename}"
                filepath = os.path.join(current_app.config['UPLOAD_FOLDER'], unique_filename)
                file.save(filepath)
                
                # Database entry
                new_image = DBImage(uploader_id=current_user.id, filename=unique_filename)
                db.session.add(new_image)
                db.session.flush() # Get ID before commit
                
                # Run Pipeline
                faces_meta, _ = pipeline.process_image(
                    filepath, 
                    blur_minors=False, 
                    child_threshold=threshold
                )
                
                for face in faces_meta:
                    new_face = DBFace(
                        image_id=new_image.id,
                        bounding_box=",".join(map(str, face['box'])),
                        age_class=face['age_class'],
                        confidence=face['confidence'],
                        landmarks=json.dumps(face['landmarks'])
                    )
                    db.session.add(new_face)
                
                processed_results.append({
                    'image_id': new_image.id,
                    'faces_detected': len(faces_meta)
                })
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'results': processed_results,
            'count': len(processed_results)
        }), 201

    except Exception as e:
        logger.exception("Batch image upload failed")
        db.session.rollback()
        return jsonify({'error': f'Internal upload error: {str(e)}'}), 500

@api_bp.route('/image/<int:image_id>', methods=['GET'])
def get_image(image_id):
    """Retrieves an image. Supports 'blurred' query param."""
    try:
        force_blur = request.args.get('blurred', 'false').lower() == 'true'
        return serve_requested_image(image_id, as_attachment=False, force_blur=force_blur)
    except Exception as e:
        logger.error(f"Error retrieving image {image_id}: {str(e)}")
        return jsonify({'error': 'Failed to retrieve image'}), 500

@api_bp.route('/download/<int:image_id>', methods=['GET'])
def download_image(image_id):
    """Downloads an image. Defaults to blurred version unless specified."""
    try:
        # Default to blurred for privacy safety unless explicitly requested as original
        force_blur = request.args.get('original', 'false').lower() == 'false'
        return serve_requested_image(image_id, as_attachment=True, force_blur=force_blur)
    except Exception as e:
        logger.error(f"Error downloading image {image_id}: {str(e)}")
        return jsonify({'error': 'Failed to download image'}), 500

@api_bp.route('/faces/<int:image_id>', methods=['GET'])
@login_required
def get_faces(image_id):
    """Returns detected face metadata for an image."""
    try:
        # Security: Ensure image exists and belongs to current user
        img = db.session.get(DBImage, image_id)
        if not img or img.uploader_id != current_user.id:
            return jsonify({'error': 'Unauthorized access or image not found'}), 403
            
        faces = DBFace.query.filter_by(image_id=image_id).all()
        return jsonify({
            'image_id': image_id,
            'faces': [{
                'id': f.id,
                'age_class': f.age_class,
                'confidence': round(f.confidence, 4),
                'box': [int(x) for x in f.bounding_box.split(',')]
            } for f in faces]
        })
    except Exception as e:
        logger.error(f"Error fetching faces for image {image_id}: {str(e)}")
        return jsonify({'error': 'Failed to fetch face data'}), 500

