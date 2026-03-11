from flask import Flask, jsonify, send_file, abort
from dotenv import load_dotenv
import os
from pathlib import Path

load_dotenv()

app = Flask(__name__)

OUTPUTS_DIR = Path(__file__).parent / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)


@app.route('/config')
def config():
    return jsonify({
        'baseUrl': os.getenv('MODAL_API_URL'),
        'keyId':   os.getenv('MODAL_KEY'),
        'secret':  os.getenv('MODAL_SECRET'),
    })


@app.route('/')
def index():
    return send_file('index.html')


@app.route('/outputs')
def list_outputs():
    files = sorted(
        f.name for f in OUTPUTS_DIR.iterdir()
        if f.is_file() and f.suffix == '.png'
    )
    return jsonify({'files': files})


@app.route('/outputs/<path:filename>')
def serve_output(filename):
    filepath = OUTPUTS_DIR / filename
    if not filepath.exists() or not filepath.is_file():
        abort(404)
    # Prevent path traversal
    if not filepath.resolve().is_relative_to(OUTPUTS_DIR.resolve()):
        abort(403)
    return send_file(filepath, mimetype='image/png', conditional=True)


if __name__ == '__main__':
    app.run(port=5173, debug=True)