import os
from pathlib import Path

import dspy


def load_dotenv():
    env_file = Path(__file__).with_name(".env")
    if not env_file.is_file():
        return

    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        name, separator, value = line.partition("=")
        if separator and name.strip() == "GEMINI_API_KEY":
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            if not os.environ.get("GEMINI_API_KEY", "").strip():
                os.environ["GEMINI_API_KEY"] = value


load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY", "").strip()
if not api_key.startswith("AIza"):
    raise ValueError(
        "GEMINI_API_KEY must be a Google AI Studio API key starting with 'AIza'. "
        "Set it in .env or run: export GEMINI_API_KEY=\"AIza...\""
    )

# 1. Configure Gemini as the language model (uses free tier Flash model)
lm = dspy.LM(
    "gemini/gemini-3.5-flash-lite",
    api_key=api_key,
    temperature=0.3,
)
dspy.configure(lm=lm)

# 2. Define the Chatbot's Signature (Input -> Output contract)
class SupportBot(dspy.Signature):
    """Answer customer technical questions clearly, concisely, and politely."""
    customer_message: str = dspy.InputField()
    bot_reply: str = dspy.OutputField()


# 3. Build the base chatbot module
class Chatbot(dspy.Module):
    def __init__(self):
        super().__init__()
        self.generate = dspy.ChainOfThought(SupportBot)

    def forward(self, customer_message):
        return self.generate(customer_message=customer_message)


# 4. Create training examples (Input -> Ideal Output)
trainset = [
    dspy.Example(
        customer_message="My app crashes every time I click export.",
        bot_reply="Sorry about the crash. Please share your OS version and whether the crash happens on all file sizes so we can pinpoint the issue."
    ).with_inputs("customer_message"),
    dspy.Example(
        customer_message="I was charged twice this month!",
        bot_reply="I apologize for the duplicate charge. I can help get that refunded right away—please share your account email or invoice ID."
    ).with_inputs("customer_message"),
    dspy.Example(
        customer_message="How do I reset my password?",
        bot_reply="You can reset your password on the login screen by clicking 'Forgot Password' and entering your registered email address."
    ).with_inputs("customer_message"),
]


# 5. Define the Judge / Evaluation Metric
class JudgeReply(dspy.Signature):
    """Evaluate if the bot_reply is polite, accurate, and directly addresses the customer_message."""
    customer_message: str = dspy.InputField()
    expected_reply: str = dspy.InputField()
    actual_reply: str = dspy.InputField()
    is_good: bool = dspy.OutputField(desc="True if the actual_reply is helpful, polite, and accurate.")

judge = dspy.Predict(JudgeReply)

def evaluation_metric(example, prediction, trace=None):
    verdict = judge(
        customer_message=example.customer_message,
        expected_reply=example.bot_reply,
        actual_reply=prediction.bot_reply,
    )
    return bool(verdict.is_good)


# 6. Run the Optimization Loop
print("Running prompt optimization loop...")
optimizer = dspy.BootstrapFewShot(
    metric=evaluation_metric,
    max_bootstrapped_demos=2,
    max_labeled_demos=2,
)

optimized_bot = optimizer.compile(Chatbot(), trainset=trainset)

# 7. Test the optimized chatbot and inspect the generated prompt
test_query = "Your website won't let me update my billing card."
response = optimized_bot(customer_message=test_query)

print("\n--- Optimized Bot Reply ---")
print(response.bot_reply)

print("\n--- Inspecting the Auto-Engineered Prompt ---")
lm.inspect_history(n=1)


optimized_bot.save("compiled_support_bot.json")