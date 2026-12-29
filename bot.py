
import asyncio
import logging
import os
import pickle

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction, ParseMode
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    ConversationHandler,
    MessageHandler,
    filters,
)

from navigate import find_shortest_path, generate_instructions

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Conversation States
(
    CHOOSING_LANG,
    CHOOSING_METHOD,
    SELECTING_START,
    WAITING_PHOTO,
    SELECTING_DEST,
) = range(5)

# Load campus graph
with open("campus_graph.pkl", "rb") as f:
    GRAPH = pickle.load(f)

# Localization Dictionary
TEXTS = {
    "en": {
        "welcome": "Welcome to Campus Navigator! 🗺️\nPlease select your language:",
        "method_prompt": "How would you like to set your current location?",
        "btn_photo": "📷 Send Photo (Auto-Detect)",
        "btn_manual": "📍 Pick Start Location (Manual)",
        "send_photo_prompt": "Please send a clear photo of your surroundings to detect your location 📸",
        "select_start": "Select your **current location**:",
        "detected_start": "✅ Detected location: **{start}**\n\nNow, select your **destination**:",
        "selected_start": "Selected start point: **{start}**\n\nNow, select your **destination**:",
        "same_node": "⚠️ Your start location and destination are the same! Type /start to try again.",
        "no_start": "⚠️ No current location set. Please send a photo or pick a start point first.",
        "invalid_node": "⚠️ One of the selected nodes is unknown. Please try again.",
        "no_path": "⚠️ No route could be found between those two locations. Please try again.",
        "generating": "🚀 **Generating step-by-step route** from **{start}** to **{dest}**...",
        "cancelled": "Navigation cancelled. Type /start to begin again.",
        "step_prefix": "📍 **Step {num}**\n",
    },
    "ar": {
        "welcome": "مرحباً بك في دليل الحرم الجامعي! 🗺️\nالرجاء اختيار اللغة:",
        "method_prompt": "كيف ترغب في تحديد موقعك الحالي؟",
        "btn_photo": "📷 إرسال صورة (تحديد تلقائي)",
        "btn_manual": "📍 اختيار الموقع يدوياً",
        "send_photo_prompt": "الرجاء إرسال صورة واضحة للمكان المحيط بك لتحديد موقعك 📸",
        "select_start": "اختر **موقعك الحالي**:",
        "detected_start": "✅ تم تحديد الموقع: **{start}**\n\nالآن، اختر **وجهتك**:",
        "selected_start": "تم اختيار نقطة البداية: **{start}**\n\nالآن، اختر **وجهتك**:",
        "same_node": "⚠️ نقطة البداية والوجهة هما نفس المكان! اكتب /start للمحاولة مجدداً.",
        "no_start": "⚠️ لم يتم تحديد موقع البداية. الرجاء إرسال صورة أو اختيار نقطة البداية أولاً.",
        "invalid_node": "⚠️ إحدى النقاط المحددة غير معروفة. الرجاء المحاولة مجدداً.",
        "no_path": "⚠️ لم يتم العثور على مسار بين هذه المواقع. الرجاء المحاولة مجدداً.",
        "generating": "🚀 **جاري إنشاء المسار خطوة بخطوة** من **{start}** إلى **{dest}**...",
        "cancelled": "تم إلغاء الملاحة. اكتب /start للبدء من جديد.",
        "step_prefix": "📍 **الخطوة {num}**\n",
    },
}



# Lookup tables for Arabic instruction vocabulary.
# Keys match the raw English values produced by navigate.generate_instructions.
NODE_TEXTS = {
    "side": {"left": "الأيسر", "right": "الأيمن"},
    "turn": {
        "walk straight": "واصل السير للأمام",
        "turn right": "انعطف يميناً",
        "turn left": "انعطف يساراً",
        "turn around": "استدر للخلف",
    },
    "action": {"up": "للأعلا", "down": "للاسفل"},
    "level": {"1": "الطابق الواحد", "2": "الطابق الثاني"},
}

# Short Arabic phrases used inside instruction templates.
AR_PHRASES = {
    "You have arrived at": "لقد وصلت إلى",
}


def _(phrase: str, lang: str) -> str:
    """Return the Arabic translation of a fixed English phrase."""
    return AR_PHRASES.get(phrase, phrase)


def translate_name(name: str, lang: str) -> str:
    """Translate a node's English display name into Arabic."""
    if lang != "ar":
        return name
    return NODE_NAMES_AR.get(name, name)


# Optional fallback dictionary if your GRAPH nodes don't have 'name_ar' key yet:
NODE_NAMES_AR = {
    "library": "المكتبة",
    "training building": "مبنى التدريب",
    "1st licturer hall": "قاعة المحاضرات الأولى",
    "HIAST ENTRANCE": "مدخل المعهد العالي",
    "student affaires": "شؤون الطلاب",
}


def build_node_keyboard(prefix: str, lang: str = "en"):
    keyboard = []
    for node_id, data in GRAPH.items():
        # 1. First preference: 'name_ar' key if defined in your campus_graph.pkl
        # 2. Second preference: Lookup in NODE_NAMES_AR dictionary
        # 3. Default: English name from graph data
        if lang == "ar":
            name = data.get(
                "name_ar", NODE_NAMES_AR.get(data["name"], data["name"])
            )
        else:
            name = data["name"]

        button = InlineKeyboardButton(
            text=f"📍 {name}", callback_data=f"{prefix}_{node_id}"
        )
        keyboard.append([button])
    return InlineKeyboardMarkup(keyboard)


# -------------------------------------------------------------------
# 1. LANGUAGE & METHOD SELECTION
# -------------------------------------------------------------------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    keyboard = [
        [
            InlineKeyboardButton("🇸🇾 العربية", callback_data="lang_ar"),
            InlineKeyboardButton("🇬🇧 English", callback_data="lang_en"),
        ]
    ]
    await update.message.reply_text(
        TEXTS["en"]["welcome"], reply_markup=InlineKeyboardMarkup(keyboard)
    )
    return CHOOSING_LANG


async def lang_chosen(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> int:
    query = update.callback_query
    await query.answer()

    lang = query.data.split("_")[1]
    context.user_data["lang"] = lang
    t = TEXTS[lang]

    keyboard = [
        [InlineKeyboardButton(t["btn_photo"], callback_data="method_photo")],
        [InlineKeyboardButton(t["btn_manual"], callback_data="method_manual")],
    ]
    await query.edit_message_text(
        t["method_prompt"], reply_markup=InlineKeyboardMarkup(keyboard)
    )
    return CHOOSING_METHOD


async def method_chosen(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> int:
    query = update.callback_query
    await query.answer()
    lang = context.user_data.get("lang", "en")
    t = TEXTS[lang]

    if query.data == "method_photo":
        await query.edit_message_text(t["send_photo_prompt"])
        return WAITING_PHOTO

    elif query.data == "method_manual":
        await query.edit_message_text(
            t["select_start"],
            parse_mode=ParseMode.MARKDOWN,
            reply_markup=build_node_keyboard("start", lang),
        )
        return SELECTING_START


# -------------------------------------------------------------------
# 2. LOCATION RESOLUTION
# -------------------------------------------------------------------
async def handle_photo(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> int:
    chat_id = update.effective_chat.id
    lang = context.user_data.get("lang", "en")
    t = TEXTS[lang]

    await context.bot.send_chat_action(
        chat_id=chat_id, action=ChatAction.TYPING
    )
    photo_file = await update.message.photo[-1].get_file()

    predicted_node_id = 1  # Placeholder node ID
    context.user_data["start_node"] = predicted_node_id
    start_name = GRAPH[predicted_node_id]["name"]

    await update.message.reply_text(
        t["detected_start"].format(start=start_name),
        parse_mode=ParseMode.MARKDOWN,
        reply_markup=build_node_keyboard("dest", lang),
    )
    return SELECTING_DEST


async def start_node_selected(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> int:
    query = update.callback_query
    await query.answer()
    lang = context.user_data.get("lang", "en")
    t = TEXTS[lang]

    node_id = int(query.data.split("_")[1])
    context.user_data["start_node"] = node_id
    start_name = GRAPH[node_id]["name"]

    await query.edit_message_text(
        t["selected_start"].format(start=start_name),
        parse_mode=ParseMode.MARKDOWN,
        reply_markup=build_node_keyboard("dest", lang),
    )
    return SELECTING_DEST


# Delay between consecutive step messages; tune to stay under Telegram's
# flood-control limits for the bot's chat.
STEP_DELAY = 0.4


def _parse_node_id(raw: str, prefix: str) -> int:
    """Extract the node id from a callback payload like 'dest_2'.

    Raises ValueError on malformed input so callers can fail fast instead
    of letting an unexpected payload propagate.
    """
    try:
        return int(raw.split("_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Malformed {prefix!r} callback data: {raw!r}") from exc


def _format_caption(
    step: dict, index: int, lang: str, t: dict, is_final: bool
) -> str:
    """Localize a step and prepend the numbered prefix (except the arrival step)."""
    instruction_text = translate_instruction(step, lang)
    if is_final:
        return instruction_text
    return f"{t['step_prefix'].format(num=index)}{instruction_text}"


async def _send_steps(
    context: ContextTypes.DEFAULT_TYPE,
    chat_id: int,
    lang: str,
    t: dict,
    steps: list,
) -> None:
    """Stream each navigation step to the chat, interleaving typing/upload actions."""
    total = len(steps)
    for index, step in enumerate(steps, start=1):
        is_final = index == total
        caption = _format_caption(step, index, lang, t, is_final)
        image_path = step.get("image_path")

        if image_path and os.path.exists(image_path):
            await context.bot.send_chat_action(
                chat_id=chat_id, action=ChatAction.UPLOAD_PHOTO
            )
            with open(image_path, "rb") as photo:
                await context.bot.send_photo(
                    chat_id=chat_id,
                    photo=photo,
                    caption=caption,
                    parse_mode=ParseMode.MARKDOWN,
                )
        else:
            await context.bot.send_chat_action(
                chat_id=chat_id, action=ChatAction.TYPING
            )
            await context.bot.send_message(
                chat_id=chat_id, text=caption, parse_mode=ParseMode.MARKDOWN
            )

        await asyncio.sleep(STEP_DELAY)


# -------------------------------------------------------------------
# 3. ROUTE DISPATCH & INSTRUCTION TRANSLATION
# -------------------------------------------------------------------
async def dest_node_selected(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> int:
    query = update.callback_query
    await query.answer()

    dest_id = int(query.data.split("_")[1])
    start_id = context.user_data.get("start_node")
    chat_id = update.effective_chat.id
    lang = context.user_data.get("lang", "en")
    t = TEXTS[lang]

    # Handle same start and destination node error
    if start_id == dest_id:
        await query.edit_message_text(t["same_node"])
        return ConversationHandler.END

    # Show initial status action
    await context.bot.send_chat_action(
        chat_id=chat_id, action=ChatAction.TYPING
    )

    # Fetch node names (supporting Arabic fallback if available in graph)
    start_node = GRAPH[start_id]
    dest_node = GRAPH[dest_id]
    start_name = (
        start_node.get("name_ar", start_node["name"])
        if lang == "ar"
        else start_node["name"]
    )
    dest_name = (
        dest_node.get("name_ar", dest_node["name"])
        if lang == "ar"
        else dest_node["name"]
    )

    # Edit menu to notify route generation state
    await query.edit_message_text(
        t["generating"].format(start=start_name, dest=dest_name),
        parse_mode=ParseMode.MARKDOWN,
    )

    # 1. Calculate path and pass the selected language directly to navigate.py
    path = find_shortest_path(GRAPH, start_id, dest_id)
    steps = generate_instructions(GRAPH, path, lang=lang)

    # 2. Iterate through all generated steps (including final arrival)
    for step in steps:
        step_num = step["step_number"]
        instruction_text = step["instruction"]
        image_path = step["image_path"]

        # Format header based on arrival vs intermediate step
        if step_num == len(steps):
            caption = instruction_text
        else:
            caption = f"{t['step_prefix'].format(num=step_num)}{instruction_text}"

        # 3. Send photo with uploading status indicator if image exists
        if image_path and os.path.exists(image_path):
            await context.bot.send_chat_action(
                chat_id=chat_id, action=ChatAction.UPLOAD_PHOTO
            )
            with open(image_path, "rb") as photo:
                await context.bot.send_photo(
                    chat_id=chat_id,
                    photo=photo,
                    caption=caption,
                    parse_mode=ParseMode.MARKDOWN,
                )
        else:
            # Fallback to text message with typing indicator
            await context.bot.send_chat_action(
                chat_id=chat_id, action=ChatAction.TYPING
            )
            await context.bot.send_message(
                chat_id=chat_id, text=caption, parse_mode=ParseMode.MARKDOWN
            )

        # Brief pause to ensure strict arrival sequence in Telegram
        await asyncio.sleep(0.4)

    return ConversationHandler.END


async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    lang = context.user_data.get("lang", "en")
    await update.message.reply_text(TEXTS[lang]["cancelled"])
    return ConversationHandler.END


# -------------------------------------------------------------------
# 4. ENTRYPOINT
# -------------------------------------------------------------------
def main():
    TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

    if not TOKEN:
      raise RuntimeError("TELEGRAM_BOT_TOKEN is not set")

    app = Application.builder().token(TOKEN).build()

    conv_handler = ConversationHandler(
        entry_points=[CommandHandler("start", start)],
        states={
            CHOOSING_LANG: [
                CallbackQueryHandler(lang_chosen, pattern="^lang_")
            ],
            CHOOSING_METHOD: [
                CallbackQueryHandler(method_chosen, pattern="^method_")
            ],
            SELECTING_START: [
                CallbackQueryHandler(start_node_selected, pattern="^start_")
            ],
            WAITING_PHOTO: [
                MessageHandler(filters.PHOTO, handle_photo)
            ],
            SELECTING_DEST: [
                CallbackQueryHandler(dest_node_selected, pattern="^dest_")
            ],
        },
        fallbacks=[CommandHandler("cancel", cancel)],
    )

    app.add_handler(conv_handler)
    print("🤖 Multi-Language Navigation Bot is running...")
    app.run_polling()


if __name__ == "__main__":
    main()