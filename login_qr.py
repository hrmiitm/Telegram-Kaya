"""QR login for Telegram without sharing OTP codes in chat."""
import asyncio
import os
from pathlib import Path

import qrcode
from dotenv import load_dotenv
from telethon import TelegramClient
from telethon.errors import SessionPasswordNeededError

load_dotenv()
API_ID = int(os.environ["TG_API_ID"])
API_HASH = os.environ["TG_API_HASH"]
SESSION = os.environ.get("TG_SESSION", "telecall")
QR_PATH = Path("telegram-login-qr.png")

async def main():
    client = TelegramClient(SESSION, API_ID, API_HASH)
    await client.connect()
    if await client.is_user_authorized():
        me = await client.get_me()
        print(f"Already logged in as: {me.first_name} (id={me.id}, phone=+{me.phone})")
        await client.disconnect()
        return

    qr_login = await client.qr_login()
    img = qrcode.make(qr_login.url)
    img.save(QR_PATH)
    print(f"QR_URL={qr_login.url}")
    print(f"QR_PATH={QR_PATH.resolve()}")
    print("Scan this from Telegram mobile: Settings > Devices > Link Desktop Device")
    try:
        await qr_login.wait(timeout=180)
    except SessionPasswordNeededError:
        password = input("Two-step verification password: ")
        await client.sign_in(password=password)
    me = await client.get_me()
    print(f"Logged in as: {me.first_name} (id={me.id}, phone=+{me.phone})")
    await client.disconnect()

asyncio.run(main())
