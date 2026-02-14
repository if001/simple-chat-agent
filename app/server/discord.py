# bot.py
import os
import re
import textwrap
from typing import Optional, Tuple
from urllib.parse import urlparse

import discord
from dotenv import load_dotenv
from app.agent.graph import ReActAgentApp

load_dotenv()
_debug1 = os.getenv("OLLAMA_BASE_URL")
_debug2 = os.getenv("OLLAMA_MODEL")
print("load env: base_url: ", _debug1)
print("load env: model: ", _debug2)

TOKEN = os.getenv("DISCORD_BOT_TOKEN")


DISCORD_MESSAGE_LIMIT = 2000


def chunk_message(text: str, limit: int = DISCORD_MESSAGE_LIMIT) -> list[str]:
    """Discord 2000 文字制限に合わせて分割（改行優先、最後は強制分割）"""
    chunks, buf = [], ""
    for line in text.splitlines(keepends=True):
        if len(buf) + len(line) > limit:
            chunks.append(buf)
            buf = line
        else:
            buf += line
    if buf:
        chunks.append(buf)
    final = []
    for c in chunks:
        if len(c) <= limit:
            final.append(c)
        else:  # 非常に長い行を強制分割
            for i in range(0, len(c), limit):
                final.append(c[i : i + limit])
    return final


intents = discord.Intents.default()
intents.message_content = (
    True  # メッセージ本文の取得を許可（Bot設定画面でも有効化が必要）
)
intents.guilds = True
intents.messages = True


class AIChatBot(discord.Client):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        convo_dir = os.getenv("CONVO_DIR", "./data/conversations")
        chroma_dir = os.getenv("CHROMA_DIR", "./data/chroma")

        self.app = ReActAgentApp(convo_dir=convo_dir, chroma_dir=chroma_dir)
        self.conversation_id = "default"
        print("prepare done...")

    async def on_ready(self):
        print(f"Logged in as {self.user} (id={self.user.id})")

    async def on_message(self, message: discord.Message):
        # 自分は無視
        if message.author.bot:
            return

        # メンションされていなければ無視
        if not self.user or self.user not in message.mentions:
            return

        # すでにスレッド内→親メッセージ側でスレッドにまとめたいので無視（必要なら変更OK）
        if isinstance(message.channel, discord.Thread):
            return

        ## はじめの改行はmenssionの@だとして取り除く
        user_input = ""
        part_message = message.content.split("\n", 1)
        if len(part_message) > 1:
            user_input = part_message[1]
        else:
            user_input = message.content

        try:
            async with message.channel.typing():
                ans = self.app.invoke(
                    conversation_id=self.conversation_id, user_input=user_input
                )
                await message.channel.send(ans)
        except Exception as e:
            await message.reply(f"エラーが発生しました: {e}")


client = AIChatBot(intents=intents)

if __name__ == "__main__":
    if not TOKEN:
        raise SystemExit(
            "DISCORD_BOT_TOKEN が未設定です（.env に DISCORD_BOT_TOKEN=...）。"
        )
    client.run(TOKEN)
