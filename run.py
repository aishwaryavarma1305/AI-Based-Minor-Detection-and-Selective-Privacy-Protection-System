import os
import logging
from app import create_app

# The app handles logging configuration internally
logger = logging.getLogger(__name__)

# Load from .env if available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

app = create_app()

if __name__ == '__main__':
    # Startup verification
    host = os.environ.get('APP_HOST', '0.0.0.0')
    port = int(os.environ.get('APP_PORT', 5001))
    debug = os.environ.get('APP_DEBUG', 'True').lower() == 'true'
    
    logger.info(f"Starting Privacy Protection System on {host}:{port} (debug={debug})")
    
    # Run development server
    app.run(host=host, port=port, debug=debug)

