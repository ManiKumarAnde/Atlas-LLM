"""
Dataset builder for ATLAS-PF Phase 7:
1. 100 diverse evaluation prompts across 7 domains (with unit tests for code & math)
2. Held-out text corpus for causal perplexity evaluation
3. Lightweight distillation corpus for recovery fine-tuning
"""

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# 1. 100 Multi-Category Evaluation Prompts
# ---------------------------------------------------------------------------
def build_eval_prompts():
    prompts = []

    # Category 1: Mathematics & Arithmetic (20 prompts)
    math_items = [
        ("Calculate 25 * 4.", "100", "25 * 4 = 100"),
        ("What is 15 + 27?", "42", "15 + 27 = 42"),
        ("Compute 144 / 12.", "12", "144 / 12 = 12"),
        ("What is 2 to the power of 8?", "256", "2^8 = 256"),
        ("What is 50 percent of 80?", "40", "50% of 80 is 40"),
        ("If a triangle has angles 60 and 70 degrees, what is the third angle?", "50", "180 - (60 + 70) = 50 degrees"),
        ("What is the square root of 81?", "9", "The square root of 81 is 9"),
        ("Calculate 7 * 8 + 6.", "62", "7 * 8 = 56; 56 + 6 = 62"),
        ("What is 1000 minus 357?", "643", "1000 - 357 = 643"),
        ("What is 13 * 13?", "169", "13 * 13 = 169"),
        ("Find the perimeter of a rectangle with length 8 and width 5.", "26", "2 * (8 + 5) = 26"),
        ("What is the prime factorization of 18?", "2 * 3^2", "18 = 2 * 3 * 3"),
        ("Calculate 99 / 9.", "11", "99 / 9 = 11"),
        ("What is 4 factorial (4!)?", "24", "4! = 4 * 3 * 2 * 1 = 24"),
        ("If x + 5 = 12, what is x?", "7", "x = 12 - 5 = 7"),
        ("What is 15% of 200?", "30", "0.15 * 200 = 30"),
        ("Calculate 3^4.", "81", "3 * 3 * 3 * 3 = 81"),
        ("What is the remainder when 37 is divided by 5?", "2", "37 = 7 * 5 + 2"),
        ("Solve for y: 2*y = 18.", "9", "y = 18 / 2 = 9"),
        ("What is the area of a square with side length 6?", "36", "6 * 6 = 36")
    ]
    for q, ans, exp in math_items:
        prompts.append({
            "id": f"math_{len(prompts)+1:03d}",
            "category": "mathematics",
            "prompt": f"Solve this math problem: {q}\nAnswer:",
            "expected_answer": ans,
            "reference_explanation": exp,
            "eval_type": "exact_reasoning"
        })

    # Category 2: Logical Reasoning (15 prompts)
    logic_items = [
        ("All mammals are warm-blooded. All dogs are mammals. Are dogs warm-blooded?", "Yes", "Yes, dogs are warm-blooded."),
        ("If today is Monday, what day will it be in 3 days?", "Thursday", "Monday + 3 days = Thursday."),
        ("A is taller than B. B is taller than C. Who is the tallest?", "A", "A is the tallest."),
        ("If all roses are flowers and some flowers fade quickly, do all roses fade quickly?", "No", "No, not necessarily."),
        ("A clock shows 3:00. What angle in degrees do the hands make?", "90", "90 degrees."),
        ("If it rains, the grass gets wet. The grass is not wet. Did it rain?", "No", "No, modus tollens applies."),
        ("There are 5 birds on a fence. 2 fly away. How many remain?", "3", "5 - 2 = 3 birds remain."),
        ("Tom is older than Sam. Sam is older than Bob. Is Bob younger than Tom?", "Yes", "Yes, Bob is younger than Tom."),
        ("If no cats are dogs, and all tigers are cats, are any tigers dogs?", "No", "No tigers are dogs."),
        ("You have two coins totaling 30 cents. One is not a nickel. What are the coins?", "Quarter and nickel", "A quarter (25) and a nickel (5). One is not a nickel (it's a quarter)."),
        ("A father is 30 years older than his son. In 5 years, how much older is the father?", "30", "Still 30 years older."),
        ("If an electric train travels north, which direction does the smoke blow?", "None", "Electric trains do not produce smoke."),
        ("True or False: If X is greater than Y, then Y is less than X.", "True", "True."),
        ("If John is in New York, is John in the United States?", "Yes", "Yes, New York is in the US."),
        ("A box contains 3 red balls and 2 blue balls. What is the probability of drawing a red ball?", "3/5", "3 out of 5, or 60%.")
    ]
    for q, ans, exp in logic_items:
        prompts.append({
            "id": f"logic_{len(prompts)+1:03d}",
            "category": "reasoning",
            "prompt": f"Answer this logic question concisely: {q}\nAnswer:",
            "expected_answer": ans,
            "reference_explanation": exp,
            "eval_type": "exact_reasoning"
        })

    # Category 3: Python Programming (20 prompts)
    prog_items = [
        ("Write a function `add(a, b)` that returns the sum of a and b.", "add", "def add(a, b):\n    return a + b", "assert add(2, 3) == 5\nassert add(-1, 1) == 0"),
        ("Write a function `is_even(n)` that returns True if n is even, False otherwise.", "is_even", "def is_even(n):\n    return n % 2 == 0", "assert is_even(4) == True\nassert is_even(7) == False"),
        ("Write a function `square(x)` that returns the square of x.", "square", "def square(x):\n    return x * x", "assert square(5) == 25\nassert square(-3) == 9"),
        ("Write a function `max_two(a, b)` that returns the larger of a and b.", "max_two", "def max_two(a, b):\n    return max(a, b)", "assert max_two(10, 20) == 20\nassert max_two(5, 1) == 5"),
        ("Write a function `length(s)` that returns the length of string s.", "length", "def length(s):\n    return len(s)", "assert length('hello') == 5\nassert length('') == 0"),
        ("Write a function `multiply(a, b)` that returns a times b.", "multiply", "def multiply(a, b):\n    return a * b", "assert multiply(3, 4) == 12\nassert multiply(0, 5) == 0"),
        ("Write a function `reverse_string(s)` that returns the reversed string.", "reverse_string", "def reverse_string(s):\n    return s[::-1]", "assert reverse_string('abc') == 'cba'"),
        ("Write a function `is_positive(n)` that returns True if n > 0.", "is_positive", "def is_positive(n):\n    return n > 0", "assert is_positive(5) == True\nassert is_positive(-2) == False"),
        ("Write a function `first_element(lst)` that returns the first item of lst.", "first_element", "def first_element(lst):\n    return lst[0]", "assert first_element([10, 20, 30]) == 10"),
        ("Write a function `last_element(lst)` that returns the last item of lst.", "last_element", "def last_element(lst):\n    return lst[-1]", "assert last_element([10, 20, 30]) == 30"),
        ("Write a function `cube(x)` that returns x cubed.", "cube", "def cube(x):\n    return x ** 3", "assert cube(2) == 8\nassert cube(3) == 27"),
        ("Write a function `is_palindrome(s)` that checks if string s is a palindrome.", "is_palindrome", "def is_palindrome(s):\n    return s == s[::-1]", "assert is_palindrome('radar') == True\nassert is_palindrome('python') == False"),
        ("Write a function `sum_list(lst)` that returns the sum of numbers in lst.", "sum_list", "def sum_list(lst):\n    return sum(lst)", "assert sum_list([1, 2, 3, 4]) == 10"),
        ("Write a function `abs_val(x)` that returns the absolute value of x.", "abs_val", "def abs_val(x):\n    return abs(x)", "assert abs_val(-5) == 5\nassert abs_val(5) == 5"),
        ("Write a function `min_two(a, b)` that returns the smaller of a and b.", "min_two", "def min_two(a, b):\n    return min(a, b)", "assert min_two(10, 20) == 10"),
        ("Write a function `count_vowels(s)` that counts vowels (a, e, i, o, u) in string s.", "count_vowels", "def count_vowels(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')", "assert count_vowels('hello') == 2\nassert count_vowels('sky') == 0"),
        ("Write a function `double_list(lst)` that multiplies each number in lst by 2.", "double_list", "def double_list(lst):\n    return [x * 2 for x in lst]", "assert double_list([1, 2, 3]) == [2, 4, 6]"),
        ("Write a function `factorial(n)` that returns n! for positive integer n.", "factorial", "def factorial(n):\n    if n <= 1: return 1\n    return n * factorial(n - 1)", "assert factorial(4) == 24\nassert factorial(0) == 1"),
        ("Write a function `to_upper(s)` that converts string s to uppercase.", "to_upper", "def to_upper(s):\n    return s.upper()", "assert to_upper('abc') == 'ABC'"),
        ("Write a function `is_empty(lst)` that returns True if list is empty.", "is_empty", "def is_empty(lst):\n    return len(lst) == 0", "assert is_empty([]) == True\nassert is_empty([1]) == False")
    ]
    for desc, fname, ref_code, test_code in prog_items:
        prompts.append({
            "id": f"prog_{len(prompts)+1:03d}",
            "category": "programming",
            "prompt": f"Write a Python function for this specification:\n{desc}\n\n```python\n",
            "expected_function_name": fname,
            "reference_code": ref_code,
            "test_code": test_code,
            "eval_type": "code_exec"
        })

    # Category 4: General QA & Facts (15 prompts)
    qa_items = [
        ("What is the capital of France?", "Paris"),
        ("What planet is known as the Red Planet?", "Mars"),
        ("What is the chemical formula for water?", "H2O"),
        ("Who wrote the play Hamlet?", "William Shakespeare"),
        ("What is the largest ocean on Earth?", "Pacific Ocean"),
        ("How many continents are there on Earth?", "7"),
        ("What is the boiling point of water in degrees Celsius?", "100"),
        ("Which gas do plants absorb during photosynthesis?", "Carbon dioxide"),
        ("What is the primary currency of Japan?", "Yen"),
        ("Who painted the Mona Lisa?", "Leonardo da Vinci"),
        ("What is the hardest natural substance on Earth?", "Diamond"),
        ("What is the capital of the United States?", "Washington, D.C."),
        ("How many legs does a spider have?", "8"),
        ("What is the speed of light in vacuum approximately (in km/s)?", "300,000 km/s"),
        ("Which organ in the human body pumps blood?", "Heart")
    ]
    for q, ans in qa_items:
        prompts.append({
            "id": f"qa_{len(prompts)+1:03d}",
            "category": "general_qa",
            "prompt": f"Question: {q}\nAnswer:",
            "expected_answer": ans,
            "eval_type": "standard"
        })

    # Category 5: Technical Knowledge (10 prompts)
    tech_items = [
        ("What does CPU stand for?", "Central Processing Unit"),
        ("In neural networks, what is the purpose of an activation function?", "Introduce non-linearity"),
        ("What data structure uses LIFO (Last In First Out)?", "Stack"),
        ("What is the time complexity of binary search?", "O(log n)"),
        ("What does HTTP stand for?", "HyperText Transfer Protocol"),
        ("What is the attention mechanism used in standard Transformers?", "Scaled dot-product attention"),
        ("What is the purpose of RMSNorm in modern LLMs?", "Normalize layer activations for training stability"),
        ("What is the main advantage of Grouped-Query Attention (GQA)?", "Reduces KV cache memory bandwidth"),
        ("What is SwiGLU?", "Swish Gated Linear Unit activation"),
        ("In deep learning, what does backpropagation compute?", "Gradients of the loss function with respect to model weights")
    ]
    for q, ans in tech_items:
        prompts.append({
            "id": f"tech_{len(prompts)+1:03d}",
            "category": "technical_knowledge",
            "prompt": f"Technical Question: {q}\nAnswer:",
            "expected_answer": ans,
            "eval_type": "standard"
        })

    # Category 6: Explanation & Concepts (10 prompts)
    exp_items = [
        ("Briefly explain what an algorithm is.", "A step-by-step procedure or set of rules to solve a problem or complete a task."),
        ("Explain what machine learning is in one sentence.", "Machine learning is a field of AI where algorithms learn patterns from data rather than following explicit rules."),
        ("What is the difference between a list and a tuple in Python?", "Lists are mutable and tuples are immutable."),
        ("Explain what a database index does.", "A database index speeds up data retrieval operations at the cost of additional storage and write time."),
        ("What is overfitting in machine learning?", "When a model learns training data noise too closely and performs poorly on unseen data."),
        ("Explain the concept of recursion.", "A programming technique where a function calls itself to solve a smaller instance of the same problem."),
        ("What is an API?", "An Application Programming Interface that allows different software applications to communicate with each other."),
        ("Explain the difference between supervised and unsupervised learning.", "Supervised learning uses labeled data while unsupervised learning finds patterns in unlabeled data."),
        ("What is the role of gradient descent in training neural networks?", "It iteratively adjusts model weights in the direction that minimizes the loss function."),
        ("What is a Transformer model in AI?", "A deep learning architecture relying on self-attention mechanisms to process sequential data in parallel.")
    ]
    for q, exp in exp_items:
        prompts.append({
            "id": f"exp_{len(prompts)+1:03d}",
            "category": "explanation",
            "prompt": f"Explain briefly: {q}\nExplanation:",
            "reference_explanation": exp,
            "eval_type": "standard"
        })

    # Category 7: Summarization & Instruction Following (10 prompts)
    inst_items = [
        ("List the primary colors.", "Red, Blue, Yellow", "Red, Blue, Yellow."),
        ("Summarize in one word: A feeling of great happiness and satisfaction.", "Joy", "Joy or Happiness."),
        ("Capitalize the following phrase: deep learning research", "DEEP LEARNING RESEARCH", "DEEP LEARNING RESEARCH"),
        ("Format these names alphabetically: Charlie, Alice, Bob", "Alice, Bob, Charlie", "Alice, Bob, Charlie"),
        ("Extract the email address from: Contact us at support@example.com for help.", "support@example.com", "support@example.com"),
        ("Convert to bullet points: apples, oranges, bananas", "• apples\n• oranges\n• bananas", "Bullet list of fruits."),
        ("Translate 'Hello' to Spanish.", "Hola", "Hola."),
        ("What is the opposite of 'expand'?", "Contract", "Contract or compress."),
        ("State whether this sentiment is Positive or Negative: 'I love this wonderful product!'", "Positive", "Positive."),
        ("Given the numbers [12, 45, 2, 8], which is the smallest?", "2", "2 is the smallest.")
    ]
    for q, ans, exp in inst_items:
        prompts.append({
            "id": f"inst_{len(prompts)+1:03d}",
            "category": "instruction_following",
            "prompt": f"Instruction: {q}\nOutput:",
            "expected_answer": ans,
            "reference_explanation": exp,
            "eval_type": "standard"
        })

    return prompts


# ---------------------------------------------------------------------------
# 2. Held-Out Text Corpus for Perplexity Evaluation
# ---------------------------------------------------------------------------
def build_eval_corpus():
    texts = [
        "The Transformer is a deep learning architecture introduced in the landmark paper Attention Is All You Need. It replaces recurrent layers with multi-head self-attention mechanisms, allowing efficient parallel training over large text corpora.",
        "In modern language models, feed-forward networks typically follow the SwiGLU design, where two linear projections are gated elementwise with a SiLU activation before projecting back to the hidden dimension. This structure provides powerful non-linear feature transformation.",
        "Grouped-Query Attention reduces the memory bandwidth requirement during autoregressive decoding by sharing Key and Value heads across multiple Query heads. This optimization significantly accelerates inference on resource-constrained hardware.",
        "Singular Value Decomposition factorizes an arbitrary real matrix into the product of three matrices: left singular vectors, singular values, and right singular vectors. It forms the mathematical foundation for optimal low-rank matrix approximation under the Frobenius norm.",
        "Neural network pruning and factorization aim to reduce parameter counts and computational latency without substantial degradation in task performance. Structured pruning removes entire architectural sub-modules or channels.",
        "Root Mean Square Layer Normalization normalizes activations by their root mean square value rather than subtracting the mean, simplifying computation while maintaining stable gradient propagation across deep networks.",
        "Language model evaluation commonly relies on cross-entropy loss and perplexity on held-out text. Perplexity measures the average branching factor when predicting the next token in a sequence.",
        "Knowledge distillation transfers knowledge from a large teacher model to a compact student model by training the student to match the teacher's output probability distribution through Kullback-Leibler divergence loss.",
        "Computer science algorithms rely on rigorous complexity analysis. Time complexity describes the execution duration as input size scales, while space complexity quantifies memory utilization.",
        "Linear algebra operations, particularly matrix multiplications, dominate the computational footprint of Transformer models. Optimizing linear projections directly yields substantial inference speedups."
    ]
    return [{"id": f"doc_{i+1:02d}", "text": t} for i, t in enumerate(texts)]


# ---------------------------------------------------------------------------
# 3. Distillation Corpus for Lightweight Recovery Training
# ---------------------------------------------------------------------------
def build_distill_corpus():
    pairs = [
        ("What is the purpose of an activation function in neural networks?", "Activation functions introduce non-linearities, enabling deep networks to learn complex functions beyond linear combinations."),
        ("How does causal self-attention differ from bidirectional self-attention?", "Causal self-attention uses an upper-triangular mask to prevent tokens from attending to subsequent positions, preserving the autoregressive property."),
        ("Explain the difference between parameters and hyperparameters.", "Parameters are internal weights learned during training, whereas hyperparameters are configuration settings defined before training begins."),
        ("What is the role of the learning rate in gradient descent?", "The learning rate controls the step size taken along the gradient direction to update parameters at each iteration."),
        ("What is the difference between batch gradient descent and stochastic gradient descent?", "Batch gradient descent computes gradients over the entire dataset, while stochastic gradient descent updates parameters using a single example or mini-batch."),
        ("Why are positional encodings necessary in Transformers?", "Since self-attention is permutation-equivariant, positional encodings provide the model with information about the order of tokens in the sequence."),
        ("What is weight decay in AdamW optimizer?", "Weight decay applies L2 regularization directly to parameter updates rather than mixing it with momentum and second-moment estimates."),
        ("What is cosine learning rate decay?", "Cosine annealing gradually reduces the learning rate following a cosine curve from its peak value down to a minimum floor."),
        ("What does perplexity measure in language modeling?", "Perplexity is the exponentiated cross-entropy loss, representing how well a probability model predicts a sample of text."),
        ("How does low-rank matrix approximation work?", "Low-rank approximation decomposes a large matrix into two smaller factor matrices whose product approximates the original matrix with fewer parameters.")
    ]
    return [{"id": f"distill_{i+1:02d}", "question": q, "answer": a, "text": f"Question: {q}\nAnswer: {a}"} for i, (q, a) in enumerate(pairs)]


if __name__ == "__main__":
    prompts = build_eval_prompts()
    corpus = build_eval_corpus()
    distill = build_distill_corpus()

    with open(DATA_DIR / "eval_prompts.json", "w", encoding="utf-8") as f:
        json.dump(prompts, f, indent=2)
    with open(DATA_DIR / "eval_corpus.json", "w", encoding="utf-8") as f:
        json.dump(corpus, f, indent=2)
    with open(DATA_DIR / "distill_corpus.json", "w", encoding="utf-8") as f:
        json.dump(distill, f, indent=2)

    print(f"Generated {len(prompts)} eval prompts in eval_prompts.json")
    print(f"Generated {len(corpus)} eval documents in eval_corpus.json")
    print(f"Generated {len(distill)} distillation examples in distill_corpus.json")
