"""aiogram 3.x Telegram Bot driving FastAPI Gateway & Session GPU Pod."""
from __future__ import annotations

import asyncio
import os

import httpx
from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import CommandStart
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

BOT_TOKEN = os.environ["TG_BOT_TOKEN"]
GATEWAY_URL = os.getenv("GATEWAY_URL", "http://127.0.0.1:3000")
ADMIN_USER = os.getenv("ADMIN_USER", "admin")
ADMIN_PASSWORD = os.environ["ADMIN_PASSWORD"]
ALLOWED_USERS = {int(uid) for uid in os.getenv("ALLOWED_TG_IDS", "").split(",") if uid}

router = Router()


async def _auth_headers(client: httpx.AsyncClient) -> dict[str, str]:
    r = await client.post(
        f"{GATEWAY_URL}/api/auth/login",
        json={"username": ADMIN_USER, "password": ADMIN_PASSWORD},
    )
    r.raise_for_status()
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def main_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="Старт GPU (RTX 5090 (32 GB))", callback_data="gpu:start"),
                InlineKeyboardButton(text="Стоп GPU сейчас", callback_data="gpu:stop"),
            ],
            [
                InlineKeyboardButton(text="Видео Wan 2.2 (15с)", callback_data="mode:video"),
                InlineKeyboardButton(text="Примерка одежды", callback_data="mode:tryon"),
            ],
            [
                InlineKeyboardButton(text="Обучить LoRA (1200 шагов)", callback_data="mode:lora"),
            ],
        ]
    )


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    if ALLOWED_USERS and message.from_user and message.from_user.id not in ALLOWED_USERS:
        return
    await message.answer(
        "Сессионный GPU-пайплайн готов.\n"
        "Watchdog автоматически удалит контейнер после 10 мин простоя.",
        reply_markup=main_keyboard(),
    )


@router.callback_query(F.data == "gpu:start")
async def cb_start_gpu(cb: CallbackQuery) -> None:
    await cb.answer("Поднимаю GPU Pod...")
    async with httpx.AsyncClient(timeout=260.0) as client:
        headers = await _auth_headers(client)
        r = await client.post(
            f"{GATEWAY_URL}/sessions/start",
            params={"user_id": str(cb.from_user.id)},
            headers=headers,
        )
        r.raise_for_status()
        data = r.json()
    await cb.message.answer(
        f"GPU прогрет и готов к пачке запросов.\nPod ID: <code>{data['pod_id']}</code>",
        parse_mode="HTML",
    )


@router.callback_query(F.data == "gpu:stop")
async def cb_stop_gpu(cb: CallbackQuery) -> None:
    await cb.answer("Удаляю контейнер...")
    async with httpx.AsyncClient(timeout=30.0) as client:
        headers = await _auth_headers(client)
        r = await client.post(
            f"{GATEWAY_URL}/sessions/stop",
            params={"user_id": str(cb.from_user.id)},
            headers=headers,
        )
    msg = "GPU Pod уничтожен, биллинг остановлен." if r.status_code == 200 else "Нет активной сессии."
    await cb.message.answer(msg)


async def main() -> None:
    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()
    dp.include_router(router)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
