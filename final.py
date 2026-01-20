import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# ---------------------------------
# 1️⃣ Load Hugging Face Model
# ---------------------------------
MODEL_NAME = "machan006/EMOTION_CLASSIFIER"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    return tokenizer, model

tokenizer, model = load_model()

id2label = {
    0: "sadness",
    1: "anger",
    2: "fear",
    3: "joy",
    4: "neutral"
}

# ---------------------------------
# 2️⃣ Supportive Responses
# ---------------------------------
SUPPORTIVE_RESPONSES = {
    "sadness": """🌧️ You’re feeling sad right now, and that’s okay.

Sometimes sadness comes from loss, disappointment, or feeling left behind. It can make effort feel invisible and progress slow. This doesn’t mean failure 🤍.

Many people who later became confident went through quiet phases like this. They didn’t change everything at once. They kept learning 📖 and rebuilding slowly.

You don’t need a big breakthrough today 🌱. One small step is enough.

What felt heavy today can become the beginning of something stronger ✨.
""",

    "anger": """🔥 You’re feeling frustrated, and that feeling makes sense.

Anger often appears when effort feels wasted or life feels unfair. Beneath it is the desire to improve 💪.

Many people turned this energy into learning and discipline instead of reacting.

Pause 🌬️ and focus on one thing you can control.

That fire can become fuel 🚀.
""",

    "fear": """😨 You’re feeling worried and uncertain, and you’re not alone.

Fear shows up when the future feels unclear. It’s your mind trying to protect you.

Many confident people once stood here too 🔍.

One small step toward understanding can slowly reduce fear 🌱.

What scares you today can become manageable tomorrow 🌈.
""",

    "joy": """🌟 You’re feeling happy and energized.

Joy often follows effort or clarity. These moments recharge confidence ⚡.

People who grow steadily use joy as momentum.

Use this energy wisely 🌱.

Progress is repeatable 💛.
""",

    "neutral": """⚖️ You’re feeling calm and steady.

Neutral moments allow reflection and planning 🧠.

Many people quietly build their future during calm phases.

Use this time to review habits and direction 🌱.

This is where clarity forms ✨.
"""
}

# ---------------------------------
# 3️⃣ Emotion Prediction
# ---------------------------------
def predict_emotion(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    pred_id = torch.argmax(outputs.logits).item()
    return id2label[pred_id]

# ---------------------------------
# 4️⃣ Streamlit UI
# ---------------------------------
st.set_page_config(
    page_title="Money Talks, We Hear",
    page_icon="💬",
    layout="wide"
)

st.title("💬 Money Talks, We Hear")
st.caption("A safe space to express how money-related thoughts make you feel.")

# Chat history
if "history" not in st.session_state:
    st.session_state.history = []

user_input = st.text_input(
    "Type your message here:",
    placeholder="Share what’s on your mind..."
)

def display_chat():
    for chat in st.session_state.history[::-1]:
        st.markdown(f"🧑 You: {chat['user']}")
        st.markdown(f"🤖 Bot:\n\n{chat['bot']}")
        st.markdown("---")

if user_input:
    emotion = predict_emotion(user_input)
    response = SUPPORTIVE_RESPONSES[emotion]

    st.session_state.history.append({
        "user": user_input,
        "bot": response
    })

display_chat()

# ---------------------------------
# 5️⃣ Educational Section (Downward Slides)
# ---------------------------------
st.markdown("### 📘 Learn the basics about money (optional)")

with st.expander("Tap to explore simple money concepts 💡"):
    st.markdown("""
💰 Income  
Money that comes to you regularly.  
Examples: salary, business earnings, freelance pay.

📉 Expense  
Money that goes out of your pocket.  
Examples: rent, food, bills, shopping.

🏠 Asset  
Something that puts money into your pocket over time.  
Examples: a rental house, a business, skills that earn more income.

💳 Liability  
Something that takes money out of your pocket.  
Examples: loans, credit card debt, expensive items with EMI.

🔄 Cash Flow  
The direction money moves.  
If more money comes in than goes out → positive cash flow 🙂  
If more goes out than comes in → stress and pressure 😟

📖 Simple idea inspired by Rich Dad Poor Dad  
Many people work hard for money, but financially stable people learn how money works.  
They try to build assets, control expenses, and improve cash flow slowly.  
Small awareness today can change long-term outcomes 🌱.
""")
