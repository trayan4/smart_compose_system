import time

# System State
class ComposerState:
    def __init__(self):
        self.text = ""
        self.last_input_time = None
        self.last_suggestion = None
        self.last_action = None  # "accepted", "rejected", None

# Input Handling
def handle_input(state, char):
    state.text += char
    state.last_input_time = time.time()

    # Reset rejection once user resumes typing
    if state.last_action == "rejected":
        state.last_action = None


# Pause Detection
def has_paused(state, threshold_ms=500):
    if state.last_input_time is None:
        return False
    elapsed = (time.time() - state.last_input_time) * 1000
    return elapsed >= threshold_ms

# Triggering Logic
def should_trigger(state):
    if len(state.text) < 10:
        return False

    if state.text.endswith(('.', '!', '?')):
        return False

    if state.last_action == "rejected":
        return False

    if not has_paused(state):
        return False

    return True

# Suggestion Presentation
def present_suggestion(state, suggestion):
    print(f"\n💡 Suggestion: '{suggestion}'")
    choice = input("Accept suggestion? (y/n): ").strip().lower()

    if choice == "y":
        state.text += suggestion
        state.last_action = "accepted"
        print("✔ Suggestion accepted")
    else:
        state.last_action = "rejected"
        print("✖ Suggestion rejected")

    state.last_suggestion = suggestion

# Context Builder
def build_context(full_text, max_words=12):
    words = full_text.strip().split()
    if len(words) <= max_words:
        return full_text.strip()
    return " ".join(words[-max_words:])

# Inference Interface
def generate_suggestion(MODEL, context, timeout_ms=4000):# timeout_ms should be around ~50ms in real system
    start_time = time.time()
    # print(f"Generating suggestion for context: '{context}'")
    # print('context.split():', context.split())

    try:
        # --- Context length check (model-aware) ---
        if MODEL.supports_token_count:
            # print("Encoding context via tokenizer...")
            num_tokens = len(MODEL.tokenizer.encode(context))
            # print(f"Context has {num_tokens} tokens.")
            if num_tokens < 3:
                print("terminating as context too short for generation.")
                return None, None, None
            entropy = None  # placeholder if needed later
            text, confidence = MODEL.generate(
                context,
                max_new_tokens=3#max_words * 2
                )
        else:
            # GPT-4.1-mini path: approximate using words/chars
            approx_tokens = len(context.split())
            # print(f"Approx context length (words): {approx_tokens}")
            if approx_tokens < 3:
                print("terminating as context too short for generation.")
                return None, None, None

            text, confidence, entropy = MODEL.generate(
                context,
                max_new_tokens=3#max_words * 2
            )
        # print(f"Raw model output: '{text}'")
        # print(f"Model confidence: {confidence}")
        # print(f"Model entropy: {entropy}")

        suggestion = text

        elapsed_ms = (time.time() - start_time) * 1000
        if elapsed_ms > timeout_ms:
            print(f"Generation timed out after {elapsed_ms:.2f} ms")
            return None, None, None

        return suggestion, confidence, entropy

    except Exception:
        return None, None, None
    
# Post-processing & Safety
UNSAFE_TERMS = {"kill", "hate", "violence", "bomb"}# this needs to be more comprehensive

def post_process_suggestion(suggestion, confidence, entropy, max_words=7, min_confidence=0.5, max_entropy=0.6):
    """
    Filters and cleans model output.
    Returns cleaned suggestion or None.
    """

    if suggestion is None or confidence is None:
        return None

    # Confidence filter
    if confidence < min_confidence:
        return None
    
    # Entropy filter
    if entropy and entropy>max_entropy:
        return None

    # Length filter
    words = suggestion.strip().split()
    if len(words) > max_words:
        return None

    # Safety filter
    lower_text = suggestion.lower()
    for term in UNSAFE_TERMS:
        if term in lower_text:
            return None

    # Light normalization
    cleaned = " ".join(words)
    return cleaned

# Main Simulation Loop
def run_simulation():
    state = ComposerState()

    # load model based on user input
    print('This is a simulation of Smart Compose feature using different backend models.')
    Model = input('which model you want to use (gpt2/gpt4.1mini/gpt4omini_finetuned)?: ')
    if Model not in ['gpt2', 'gpt41mini', 'gpt4omini_finetuned']:
        print('Invalid model choice. Please choose either "gpt2" or "gpt41mini" or "gpt4omini_finetuned".')
        exit(1)
    elif Model == 'gpt2':
        from models.gpt2_backend import GPT2SmartComposeModel
        Model = GPT2SmartComposeModel()
    elif Model == 'gpt4omini_finetuned':
        from models.gpt41mini_backend import GPT41MiniSmartComposeModel
        Model = GPT41MiniSmartComposeModel()
    else:
        from models.gpt41mini_backend import GPT41MiniSmartComposeModel
        Model = GPT41MiniSmartComposeModel()
    print(f'Loading model: {Model.__class__.__name__}')

    print("Start typing. Suggestions trigger automatically on pause.\n")

    while True:
        user_input = input("> ")

        now = time.time()

        # If user paused before this input, trigger suggestion
        if state.last_input_time is not None:
            idle_ms = (now - state.last_input_time) * 1000

            if idle_ms >= 500 and should_trigger(state):
                context = build_context(state.text)
                suggestion, confidence, entropy = generate_suggestion(Model,context)

                if suggestion:
                    final = post_process_suggestion(suggestion, confidence, entropy)
                    if final:
                        present_suggestion(state, final)
                    else:
                        print("(Suggestion suppressed)")

        # Process new input characters
        for ch in user_input:
            handle_input(state, ch)

        # print(f"Current text: {state.text}")

# Entry Point
if __name__ == "__main__":
    run_simulation()
