---
title: Переводчик мемов / Meme Translator
emoji: 🐱
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12.12"
app_file: app.py
pinned: false
---

**Русский** | [English](#english)

# Переводчик мемов

Переводит русский текст на меме на английский и вписывает его похожим шрифтом.

1. Загрузите мем и нажмите «Перевести».
2. Поправьте перевод или шрифт в таблице, если нужно.
3. Нажмите «Перерисовать с моими правками».

Без ключа Gemini перевод вписывается вручную. При автопереводе картинка отправляется в Google Gemini.

Стирание текста: LaMa. Распознавание: EasyOCR. Шрифты: Google Fonts. Перевод: Gemini.

---

<a id="english"></a>

# Meme Translator

Translates Russian text in a meme into English and redraws it in a similar font.

The interface is in Russian, so here is what to click:

1. Upload a meme and click **«Перевести»** (Translate).
2. Edit the translation or font in the table if needed. The columns are Russian, English and font.
3. Click **«Перерисовать с моими правками»** (Redraw with my edits).

Without a Gemini key, you type the translation in yourself. With automatic translation, the image is sent to Google Gemini.

Text removal: LaMa. Text recognition: EasyOCR. Fonts: Google Fonts. Translation: Gemini.
