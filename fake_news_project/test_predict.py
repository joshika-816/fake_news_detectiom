import requests
import base64
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
import time

BASE = "http://127.0.0.1:5000"
API = BASE + "/api/predict"


def make_test_image(text="Aliens landed in Chennai"):
    # create a simple white image with text
    img = Image.new('RGB', (800, 200), color=(255, 255, 255))
    d = ImageDraw.Draw(img)
    try:
        # Attempt to use a default TrueType font if available
        font = ImageFont.truetype("arial.ttf", 24)
    except Exception:
        font = ImageFont.load_default()
    d.text((10, 50), text, fill=(0, 0, 0), font=font)
    buf = BytesIO()
    img.save(buf, format='PNG')
    b = buf.getvalue()
    return base64.b64encode(b).decode('utf-8')


def run_remote_tests():
    # Try the external HTTP server
    print('Trying HTTP API at', API)
    time.sleep(1)
    try:
        # 1) Text test
        payload = {'text': 'Govt launches scheme to improve education across rural areas.'}
        r = requests.post(API, json=payload, timeout=5)
        print('Text test status:', r.status_code, r.text)

        # 2) URL test
        payload = {'url': 'https://www.bbc.com/news'}
        r = requests.post(API, json=payload, timeout=8)
        print('URL test status:', r.status_code, r.text[:400])

        # 3) Image test (base64)
        img_b64 = make_test_image()
        payload = {'image': img_b64}
        r = requests.post(API, json=payload, timeout=8)
        print('Image test status:', r.status_code, r.text)
        return True
    except requests.exceptions.RequestException as e:
        print('Remote tests failed (connection error):', e)
        return False


def run_local_tests():
    # Fallback to Flask test_client in-process
    print('Falling back to in-process Flask test client...')
    from app import app
    with app.test_client() as client:
        # 1) Text test
        payload = {'text': 'Govt launches scheme to improve education across rural areas.'}
        r = client.post('/api/predict', json=payload)
        print('Text test status:', r.status_code, r.get_data(as_text=True))

        # 2) URL test
        payload = {'url': 'https://www.bbc.com/news'}
        r = client.post('/api/predict', json=payload)
        print('URL test status:', r.status_code, r.get_data(as_text=True)[:400])

        # 3) Image test
        img_b64 = make_test_image()
        payload = {'image': img_b64}
        r = client.post('/api/predict', json=payload)
        print('Image test status:', r.status_code, r.get_data(as_text=True))


if __name__ == '__main__':
    print('Attempting remote HTTP tests first...')
    ok = run_remote_tests()
    if not ok:
        run_local_tests()
