import time
from app import app
import base64
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont


def make_test_image(text="Aliens landed in Chennai"):
    img = Image.new('RGB', (800, 200), color=(255, 255, 255))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except Exception:
        font = ImageFont.load_default()
    d.text((10, 50), text, fill=(0, 0, 0), font=font)
    buf = BytesIO()
    img.save(buf, format='PNG')
    b = buf.getvalue()
    return base64.b64encode(b).decode('utf-8')


def run_tests():
    with app.test_client() as client:
        # Text test
        payload = {'text': 'Govt launches scheme to improve education across rural areas.'}
        r = client.post('/api/predict', json=payload)
        print('Text test status:', r.status_code, r.get_data(as_text=True))

        # URL test
        payload = {'url': 'https://www.bbc.com/news'}
        r = client.post('/api/predict', json=payload)
        print('URL test status:', r.status_code, r.get_data(as_text=True)[:400])

        # Image test
        img_b64 = make_test_image()
        payload = {'image': img_b64}
        r = client.post('/api/predict', json=payload)
        print('Image test status:', r.status_code, r.get_data(as_text=True))


if __name__ == '__main__':
    time.sleep(1)
    run_tests()
