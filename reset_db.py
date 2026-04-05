from app import create_app, db
import os

app = create_app()
with app.app_context():
    # Delete old DB if exists
    db_path = os.path.join(app.instance_path, 'site.db')
    if os.path.exists(db_path):
        os.remove(db_path)
    
    # Create new with updated schema
    db.create_all()
    print("Database recreated with PrivacySetting model.")
