"""Optional Telegram interface. Active matches live only in memory."""

import asyncio
import os
import secrets
from collections import OrderedDict

from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from hockey_bot.match import LABELS, Match

dp = Dispatcher()
games: OrderedDict[int, Match] = OrderedDict()


def keyboard(game: Match):
    if game.state.finished:
        return None
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=name, callback_data=f"play:{game.seed}:{game.state.segment_index}:{key}"
                )
                for key, name in LABELS.items()
            ]
        ]
    )


@dp.message(CommandStart(), F.chat.type == "private")
async def start(message: Message):
    game = Match.start(secrets.randbits(63))
    games[message.chat.id] = game
    games.move_to_end(message.chat.id)
    if len(games) > 2000:
        games.popitem(last=False)
    await message.answer(game.screen(), reply_markup=keyboard(game))


@dp.callback_query()
async def turn(query: CallbackQuery):
    uid = query.from_user.id
    game = games.get(uid)
    message = query.message
    if not game or not isinstance(message, Message) or message.chat.id != uid:
        await query.answer("Начните новый матч командой /start")
        return
    try:
        action, seed, step, code = (query.data or "").split(":")
        if action != "play" or seed != str(game.seed):
            raise ValueError
        next_game = game.play(int(step), code)
    except ValueError:
        await query.answer("Кнопка устарела. Используйте последний экран матча.")
        return
    if next_game.state.finished:
        games.pop(uid)
    else:
        games[uid] = next_game
        games.move_to_end(uid)
    await query.answer()
    await message.edit_text(next_game.screen(), reply_markup=keyboard(next_game))


async def main():
    token = os.environ.get("BOT_TOKEN")
    if not token:
        raise SystemExit("Set BOT_TOKEN in the environment")
    async with Bot(token) as bot:
        await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
