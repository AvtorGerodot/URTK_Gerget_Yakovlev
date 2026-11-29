import os
import qrcode

os.makedirs("textures", exist_ok=True)

# Координаты столов доставки вне комнаты (X, Y, Z)
targets = {
    "qr_box_1.png": "3.32,2.0,0.28",
    "qr_box_2.png": "3.32,0.0,0.28",
    "qr_box_3.png": "3.32,-2.0,0.28",
}

for filename, payload in targets.items():
    qr = qrcode.QRCode(
        version=1,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=10,
        border=4,
    )
    qr.add_data(payload)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    img = img.resize((256, 256))
    img.save(os.path.join("textures", filename))
    print(f"Создан {filename} с координатами: {payload}")
