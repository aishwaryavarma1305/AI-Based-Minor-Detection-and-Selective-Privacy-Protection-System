from flask import Blueprint, render_template, request, redirect, url_for, send_from_directory, flash
from flask_login import login_required, current_user
from ..models.models import Image as DBImage, Face as DBFace, db
import os

main_bp = Blueprint('main', __name__)

@main_bp.route('/')
@login_required
def home():
    import torch
    # Dashboard stats filtered by current user
    total_images = DBImage.query.filter_by(uploader_id=current_user.id).count()
    
    # Efficiently count faces for current user's images
    total_faces = DBFace.query.join(DBImage).filter(DBImage.uploader_id == current_user.id).count()
    
    minors_count = DBFace.query.join(DBImage).filter(
        DBImage.uploader_id == current_user.id,
        DBFace.age_class == 'Child'
    ).count()
    
    protected_images = total_images  # Only user's own images
    
    images = DBImage.query.filter_by(uploader_id=current_user.id).order_by(DBImage.upload_date.desc()).limit(10).all()
    
    return render_template('home.html', 
                            total_images=total_images, 
                            total_faces=total_faces, 
                            minors_count=minors_count,
                            protected_images=protected_images,
                            images=images,
                            torch_cuda_available=torch.cuda.is_available())

@main_bp.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    return render_template('upload.html')

@main_bp.route('/image/<int:image_id>')
def image_detail(image_id):
    img_record = DBImage.query.get_or_404(image_id)
    return render_template('image_detail.html', image=img_record)

@main_bp.route('/gallery')
@login_required
def gallery():
    images = DBImage.query.filter_by(uploader_id=current_user.id).order_by(DBImage.upload_date.desc()).all()
    return render_template('gallery.html', images=images)

@main_bp.route('/batch-report')
@login_required
def batch_report():
    """Aggregated report for multiple processed images."""
    from sqlalchemy import and_
    
    ids_str = request.args.get('ids', '')
    if not ids_str:
        return redirect(url_for('main.gallery'))
        
    try:
        # Resolve IDs from query string
        id_list = [int(i.strip()) for i in ids_str.split(',') if i.strip()]
        
        # Query images with security check (must belong to uploader)
        images = DBImage.query.filter(
            and_(DBImage.id.in_(id_list), DBImage.uploader_id == current_user.id)
        ).all()
        
        if not images:
            flash("Batch data not found or unauthorized.", "error")
            return redirect(url_for('main.gallery'))

        # Aggregate Statistics
        stats = {
            'total_files': len(images),
            'total_detections': 0,
            'minor_shieds': 0,
            'safety_score': 100.0
        }
        
        for img in images:
            faces = img.faces
            stats['total_detections'] += len(faces)
            minors = [f for f in faces if f.age_class == 'Child']
            stats['minor_shieds'] += len(minors)

        return render_template('batch_report.html', images=images, stats=stats)
        
    except Exception as e:
        flash(f"Report generation error: {str(e)}", "error")
        return redirect(url_for('main.gallery'))

@main_bp.route('/privacy-settings', methods=['GET', 'POST'])
@login_required
def privacy_settings():
    from ..models.models import PrivacySetting
    
    # Ensure user has a settings record
    settings = current_user.privacy_settings
    if not settings:
        settings = PrivacySetting(user_id=current_user.id)
        db.session.add(settings)
        db.session.commit()

    if request.method == 'POST':
        try:
            settings.child_threshold = float(request.form.get('child_threshold', 0.45))
            settings.blur_intensity = int(request.form.get('blur_intensity', 21))
            db.session.commit()
            flash('Privacy protocols updated successfully.', 'success')
        except Exception as e:
            db.session.rollback()
            flash(f'Failed to update security parameters: {str(e)}', 'error')
        return redirect(url_for('main.privacy_settings'))

    return render_template('privacy_settings.html', settings=settings)
